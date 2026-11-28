// fbw_kernel.cpp - the MW fly-by-wire look-ahead (FlyByWire._score) as one native loop.
//
// Per control step k of the horizon, for every rollout b (in parallel, one MjData per thread):
//   target  = clip(pilot_k + correction_k + noise_k, lo, hi)      (pilot_0 = the pilot's command now)
//   physics = decim x mj_step from the stored full-physics state (warm start zeroed, as mujoco.rollout does)
//   one kinematics pass (mj_kinematics, mj_comPos, mj_comVel, mj_subtreeVel) -> proprioception + envelope features + costs
//   next observation (priors.next_obs)
// then the pilot (the student's action path, float32 MLP in Eigen) on all live rollouts at once.
// Rollouts that have fallen (FBW_FALL=1) are stopped: their cost is final, so they are no longer simulated.
//
// Controller (full port): begin()/finish()/step() run the whole per-step decision natively - the student's action AND its
// epistemic warning (last-layer Laplace), the MW gate with follow-through (fbw_2.py), the correction search of fbw.py's filter()
// (sampling, scoring, elite blend, warm start) and the optional two-level envelope. Python only hands over the observation.
//
// Build: see build.sh (g++ -O3 -mavx2 -mfma -fopenmp, Eigen, pybind11, MuJoCo C API from the mujoco wheel).
#include <mujoco/mujoco.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <omp.h>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

namespace py = pybind11;
using MatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VecF = Eigen::VectorXf;
using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arrf = py::array_t<float, py::array::c_style | py::array::forcecast>;

static constexpr int NOBS = 349, NJ = 29;

struct Linear { MatF W; VecF b; };          // y = x W^T + b  (torch layout W [out, in])

static inline void silu_(MatF& h) {
  float* p = h.data(); const Eigen::Index n = h.size();
  for (Eigen::Index i = 0; i < n; ++i) { float v = p[i]; p[i] = v / (1.0f + std::exp(-v)); }
}
static inline MatF lin(const MatF& x, const Linear& L) {
  MatF y = x * L.W.transpose(); y.rowwise() += L.b.transpose(); return y;
}

// The student's action path only: norm -> [encoder -> z_mu] -> body([x, z]) -> mean -> denorm.
// (uq() additionally runs the MW-distance decoder, logvar and, for LastLayer, the encoder/body a second time and a 513x513
// product; none of it affects the action.)
struct Pilot {
  VecF xm, xs, ym, ys;
  std::vector<Linear> enc, body; Linear zmu, mean; bool has_enc = false;
  Eigen::VectorXd off, sc;
  MatF Linv; float s_mean = 0.f; bool has_ll = false;       // LastLayer: inverse Cholesky factor [513,513], mean residual sd
  // normalised observation -> last hidden features h [B, hidden]
  MatF feats(const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>& X) const {
    const Eigen::Index B = X.rows();
    MatF xn = X.cast<float>();
    xn = ((xn.rowwise() - xm.transpose()).array().rowwise() / xs.transpose().array()).cwiseMax(-8.f).cwiseMin(8.f).matrix();
    MatF inp;
    if (has_enc) {
      MatF h = xn;
      for (auto& L : enc) { h = lin(h, L); silu_(h); }
      MatF z = lin(h, zmu);
      inp.resize(B, xn.cols() + z.cols()); inp << xn, z;
    } else inp = xn;
    MatF h = inp;
    for (auto& L : body) { h = lin(h, L); silu_(h); }
    return h;
  }
  // X [B, 349] (double) -> joint targets [B, 29] (double)
  void run(const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>& X, double* out) const {
    const Eigen::Index B = X.rows();
    MatF mu = lin(feats(X), mean);
    for (Eigen::Index b = 0; b < B; ++b)
      for (int j = 0; j < NJ; ++j) {
        float a = mu(b, j) * ys[j] + ym[j];
        out[b * NJ + j] = off[j] + sc[j] * (double)a;
      }
  }
  // one observation -> joint targets [29] and the warning signal epi = mean_j(sig_epi_j / ys_j) = ||Linv [h, 1]|| * mean(s)
  double decide(const double* x, double* out) const {
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> X(x, 1, NOBS);
    MatF h = feats(X); MatF mu = lin(h, mean);
    for (int j = 0; j < NJ; ++j) { float a = mu(0, j) * ys[j] + ym[j]; out[j] = off[j] + sc[j] * (double)a; }
    if (!has_ll) return 0.0;
    VecF phi(h.cols() + 1); phi.head(h.cols()) = h.row(0).transpose(); phi[h.cols()] = 1.f;
    return (double)((Linv * phi).norm() * s_mean);
  }
};

static Linear to_lin(py::dict d) {
  arrf W = d["W"].cast<arrf>(), b = d["b"].cast<arrf>();
  Linear L; L.W = Eigen::Map<const MatF>(W.data(), W.shape(0), W.shape(1));
  L.b = Eigen::Map<const VecF>(b.data(), b.shape(0)); return L;
}
static VecF to_vec(py::handle h) { arrf a = h.cast<arrf>(); return Eigen::Map<const VecF>(a.data(), a.shape(0)); }

class Kernel {
 public:
  Kernel(std::uintptr_t model_addr, std::vector<int> act, std::vector<int> qad, std::vector<int> dof, int torso, int root,
         std::vector<int> feet, int decim, int threads, py::dict pilot, arr lo, arr hi, double timestep)
      : act_(act), qad_(qad), dof_(dof), torso_(torso), root_(root), feet_(feet), decim_(decim), nthr_(threads) {
    const mjModel* src = reinterpret_cast<const mjModel*>(model_addr);
    m_ = mj_copyModel(nullptr, src);                       // the kernel's own prior (never the world's data)
    if (timestep > 0) m_->opt.timestep = timestep;         // fast mode: coarser look-ahead physics
    for (int t = 0; t < nthr_; ++t) d_.push_back(mj_makeData(m_));
    spec_ = mjSTATE_FULLPHYSICS; ns_ = mj_stateSize(m_, spec_);
    lo_.assign(lo.data(), lo.data() + NJ); hi_.assign(hi.data(), hi.data() + NJ);
    P_.xm = to_vec(pilot["xm"]); P_.xs = to_vec(pilot["xs"]); P_.ym = to_vec(pilot["ym"]); P_.ys = to_vec(pilot["ys"]);
    for (auto L : pilot["body"].cast<py::list>()) P_.body.push_back(to_lin(L.cast<py::dict>()));
    P_.mean = to_lin(pilot["mean"].cast<py::dict>());
    if (pilot.contains("enc")) {
      P_.has_enc = true;
      for (auto L : pilot["enc"].cast<py::list>()) P_.enc.push_back(to_lin(L.cast<py::dict>()));
      P_.zmu = to_lin(pilot["zmu"].cast<py::dict>());
    }
    if (pilot.contains("Linv")) {
      arrf Li = pilot["Linv"].cast<arrf>(); P_.Linv = Eigen::Map<const MatF>(Li.data(), Li.shape(0), Li.shape(1));
      P_.s_mean = to_vec(pilot["s"]).mean(); P_.has_ll = true;
    }
    arr off = pilot["off"].cast<arr>(), sc = pilot["sc"].cast<arr>();
    P_.off = Eigen::Map<const Eigen::VectorXd>(off.data(), NJ); P_.sc = Eigen::Map<const Eigen::VectorXd>(sc.data(), NJ);
  }
  ~Kernel() { for (auto d : d_) mj_deleteData(d); mj_deleteModel(m_); }

  int nstate() const { return ns_; }

  // pilot(X) for testing against torch
  arr pilot(arr X) {
    const Eigen::Index B = X.shape(0);
    arr out({(py::ssize_t)B, (py::ssize_t)NJ});
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> Xm(X.data(), B, NOBS);
    P_.run(Xm, out.mutable_data());
    return out;
  }

  struct Env { double w_fall, w_cp, w_up, w_z, w_spin, cp_tol, up_min, z_min, spin_max; bool fall, keep_warm; };
  static Env to_env(py::dict cfg) {
    Env e;
    e.w_fall = cfg["w_fall"].cast<double>(); e.w_cp = cfg["w_cp"].cast<double>(); e.w_up = cfg["w_up"].cast<double>();
    e.w_z = cfg["w_z"].cast<double>(); e.w_spin = cfg["w_spin"].cast<double>(); e.cp_tol = cfg["cp_tol"].cast<double>();
    e.up_min = cfg["up_min"].cast<double>(); e.z_min = cfg["z_min"].cast<double>(); e.spin_max = cfg["spin_max"].cast<double>();
    e.fall = cfg["fall"].cast<int>() != 0;
    // keep_warm = 1: carry MuJoCo's solver warm start along each rollout, seeded from the world's (as the world itself steps);
    // keep_warm = 0: zero it at every control step, exactly as mujoco.rollout() does in fbw.py.
    e.keep_warm = cfg.contains("keep_warm") && cfg["keep_warm"].cast<int>() != 0;
    return e;
  }

  // dT [n,H,J] corrections, E [S,H,J] noise, s0 [ns], x [349], T_pilot [J], cfg dict.
  // returns parts [B,5] (per rollout b = candidate b/S, draw b%S) and fallen [B].
  py::tuple score(arr dT, arr E, arr s0, arr x, arr Tp0, py::dict cfg, arr warm0) {
    const int n = dT.shape(0), H = dT.shape(1), S = E.shape(0), B = n * S;
    Env e = to_env(cfg);
    arr parts({(py::ssize_t)B, (py::ssize_t)5}); py::array_t<bool> fallen(B);
    std::vector<char> fl(B);
    {
      py::gil_scoped_release nogil;
      score_core(dT.data(), n, H, E.data(), S, s0.data(), x.data(), Tp0.data(), e, warm0.data(), parts.mutable_data(), fl.data());
    }
    for (int b = 0; b < B; ++b) fallen.mutable_data()[b] = fl[b] != 0;
    return py::make_tuple(parts, fallen);
  }

  // the look-ahead itself (no Python objects; call with the GIL released)
  void score_core(const double* dTp, int n, int H, const double* Ep, int S, const double* s0, const double* x, const double* Tp0,
                  const Env& e, const double* warm0, double* pp, char* fp) {
    const int B = n * S;
    const double w_fall = e.w_fall, w_cp = e.w_cp, w_up = e.w_up, w_z = e.w_z, w_spin = e.w_spin, cp_tol = e.cp_tol,
                 up_min = e.up_min, z_min = e.z_min, spin_max = e.spin_max;
    const bool fall = e.fall, keep_warm = e.keep_warm;
    const int nv = m_->nv;
    std::vector<double> warm(keep_warm ? B * (size_t)nv : 0);
    if (keep_warm) for (int b = 0; b < B; ++b) std::copy(warm0, warm0 + nv, warm.begin() + b * (size_t)nv);
    std::vector<double> st(B * (size_t)ns_), X(B * (size_t)NOBS), Tp(B * (size_t)NJ), Ts(B * (size_t)NJ);
    for (int b = 0; b < B; ++b) {
      std::copy(s0, s0 + ns_, st.begin() + b * (size_t)ns_);
      std::copy(x, x + NOBS, X.begin() + b * (size_t)NOBS);
    }
    std::fill(pp, pp + B * 5, 0.0); std::fill(fp, fp + B, 0);
    std::vector<char> stop(B, 0);
    std::vector<int> live; std::vector<double> Xl;
    using clk = std::chrono::steady_clock;
    {
      for (int k = 0; k < H; ++k) {
        // ---- pilot on every live rollout (k = 0: the pilot's command now)
        live.clear();
        for (int b = 0; b < B; ++b) if (!stop[b]) live.push_back(b);
        if (live.empty()) break;
        auto tA = clk::now();
        if (k == 0) {
          for (int b : live) std::copy(Tp0, Tp0 + NJ, Tp.begin() + b * (size_t)NJ);
        } else {
          Xl.resize(live.size() * (size_t)NOBS);
          for (size_t i = 0; i < live.size(); ++i)
            std::copy(X.begin() + live[i] * (size_t)NOBS, X.begin() + (live[i] + 1) * (size_t)NOBS, Xl.begin() + i * NOBS);
          std::vector<double> out(live.size() * (size_t)NJ);
          Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> Xm(Xl.data(), live.size(), NOBS);
          P_.run(Xm, out.data());
          for (size_t i = 0; i < live.size(); ++i)
            std::copy(out.begin() + i * NJ, out.begin() + (i + 1) * NJ, Tp.begin() + live[i] * (size_t)NJ);
        }
        auto tB = clk::now(); t_la_pilot_ += std::chrono::duration<double>(tB - tA).count();
        // ---- physics + features + cost + next observation, in parallel
        const int L = (int)live.size();
#pragma omp parallel for num_threads(nthr_) schedule(dynamic, 1)
        for (int i = 0; i < L; ++i) {
          const int b = live[i], c = b / S, s = b % S;
          mjData* d = d_[omp_get_thread_num()];
          double* T = &Ts[b * (size_t)NJ];
          for (int j = 0; j < NJ; ++j) {
            double v = Tp[b * NJ + j] + dTp[((size_t)c * H + k) * NJ + j] + Ep[((size_t)s * H + k) * NJ + j];
            T[j] = std::min(std::max(v, lo_[j]), hi_[j]);
          }
          mj_setState(m_, d, &st[b * (size_t)ns_], spec_);
          if (keep_warm) mju_copy(d->qacc_warmstart, &warm[b * (size_t)nv], nv); else mju_zero(d->qacc_warmstart, nv);
          mju_zero(d->qfrc_applied, m_->nv); mju_zero(d->xfrc_applied, 6 * m_->nbody);
          mju_zero(d->ctrl, m_->nu);
          for (int j = 0; j < NJ; ++j) d->ctrl[act_[j]] = T[j];
          for (int t = 0; t < decim_; ++t) mj_step(m_, d);
          mj_getState(m_, d, &st[b * (size_t)ns_], spec_);
          if (keep_warm) mju_copy(&warm[b * (size_t)nv], d->qacc_warmstart, nv);
          // one kinematics pass on the new state
          mj_kinematics(m_, d); mj_comPos(m_, d); mj_comVel(m_, d); mj_subtreeVel(m_, d);
          const double* q = d->qpos; const double* v = d->qvel;
          // proprioception [64]
          double p[64];
          for (int j = 0; j < NJ; ++j) { p[j] = q[qad_[j]]; p[NJ + j] = v[dof_[j]]; }
          p[58] = v[3]; p[59] = v[4]; p[60] = v[5];
          const double* R = d->xmat + 9 * torso_;
          p[61] = -R[6]; p[62] = -R[7]; p[63] = -R[8];
          // envelope features
          const double* com = d->subtree_com + 3 * root_; const double* lv = d->subtree_linvel + 3 * root_;
          double P0[3], P1[3]; mju_copy3(P0, d->xpos + 3 * feet_[0]); mju_copy3(P1, d->xpos + 3 * feet_[1]);
          double fzmin = std::min(P0[2], P1[2]);
          bool g0 = P0[2] < fzmin + 0.03, g1 = P1[2] < fzmin + 0.03;
          double h = std::max(com[2] - fzmin, 0.3);
          double om = std::sqrt(9.81 / h);
          double cp[2] = {com[0] + lv[0] / om, com[1] + lv[1] / om};
          double dist;
          if (g0 != g1) {
            const double* G = g0 ? P0 : P1;
            dist = std::hypot(cp[0] - G[0], cp[1] - G[1]);
          } else {
            double ab[2] = {P1[0] - P0[0], P1[1] - P0[1]};
            double t = ((cp[0] - P0[0]) * ab[0] + (cp[1] - P0[1]) * ab[1]) / std::max(ab[0] * ab[0] + ab[1] * ab[1], 1e-9);
            t = std::min(std::max(t, 0.0), 1.0);
            dist = std::hypot(cp[0] - (P0[0] + t * ab[0]), cp[1] - (P0[1] + t * ab[1]));
          }
          double up = R[8], z = q[2], spin = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
          double* pb = pp + 5 * (size_t)b;
          bool cont = true;
          if ((z < 0.45 || up < 0.5) && !fp[b]) {
            fp[b] = 1;
            if (fall) { pb[0] += w_fall * (H - k); stop[b] = 1; cont = false; }
          }
          if (cont) {
            double a1 = std::max(dist - cp_tol, 0.0), a2 = std::max(up_min - up, 0.0), a3 = std::max(z_min - z, 0.0),
                   a4 = std::max(spin - spin_max, 0.0);
            pb[1] += w_cp * a1 * a1; pb[2] += w_up * a2 * a2; pb[3] += w_z * a3 * a3; pb[4] += w_spin * a4 * a4;
          }
          // next observation (priors.next_obs)
          double* Xb = &X[b * (size_t)NOBS];
          double Bk[4][64];
          for (int kk = 0; kk < 4; ++kk) std::copy(Xb + 64 + 64 * kk, Xb + 128 + 64 * kk, Bk[kk]);
          std::copy(p, p + 64, Xb);
          for (int j = 0; j < NJ; ++j) { double a = (T[j] - P_.off[j]) / P_.sc[j]; Xb[320 + j] = P_.off[j] + P_.sc[j] * a; }
          for (int e = 0; e < 64; ++e) {
            Xb[64 + e] = Bk[1][e]; Xb[128 + e] = 0.5 * (Bk[1][e] + Bk[2][e]);
            Xb[192 + e] = 0.75 * Bk[2][e] + 0.25 * Bk[3][e]; Xb[256 + e] = Bk[3][e];
          }
        }
        t_la_phys_ += std::chrono::duration<double>(clk::now() - tB).count();
      }
    }
  }

  // =================================================================== the full controller (student + gate + search)
  // Search and gate settings: fbw.py's CFG, fbw_2.py's CFG2 and the two-level envelope of pm_eval_fbw2.py, as one dict.
  void configure(py::dict c) {
    C_.N = c["N"].cast<int>(); C_.H = c["H"].cast<int>(); C_.S = c["S"].cast<int>(); C_.elites = c["elites"].cast<int>();
    C_.iters = c["iters"].cast<int>(); C_.h_corr = c.contains("h_corr") ? c["h_corr"].cast<int>() : C_.H;
    C_.la_noise = c["la_noise"].cast<double>(); C_.temp = c["temp"].cast<double>(); C_.w_dev = c["w_dev"].cast<double>();
    C_.quiet = c["quiet"].cast<double>(); C_.env = to_env(c);
    arr sig = c["sig"].cast<arr>(); C_.sig.assign(sig.data(), sig.data() + NJ);
    C_.thr = c["thr"].cast<double>(); C_.latch = c["latch"].cast<int>(); C_.release = c["release"].cast<int>() != 0;
    C_.calm_n = c["calm"].cast<int>();
    C_.soft = c.contains("env_soft") ? c["env_soft"].cast<double>() : 0.0;          // 0 = no envelope (binary gate)
    C_.env_lo = c.contains("env_lo") ? c["env_lo"].cast<double>() : 0.0;
    C_.env_full = c.contains("env_full") ? c["env_full"].cast<double>() : 0.0;
    rng_.seed(c.contains("seed") ? c["seed"].cast<std::uint64_t>() : 0);
    configured_ = true; reset();
  }
  void reset() { std::fill(prev_.begin(), prev_.end(), 0.0); hold_ = 0; calm_ = 0; active_ = false; gate_ = false; }

  // Phase 1, every control step: the student's command and warning, then the gate. data_addr = the world's mjData (read only).
  // returns (gate_open, epi, T_pilot [29], seconds spent on the student)
  py::tuple begin(std::uintptr_t data_addr, arr x) {
    if (!configured_) throw std::runtime_error("configure() first");
    auto t0 = std::chrono::steady_clock::now();
    double epi;
    {
      py::gil_scoped_release nogil;
      epi = begin_core(reinterpret_cast<const mjData*>(data_addr), x.data());
    }
    double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    arr Tp(NJ); std::copy(Tp_.begin(), Tp_.end(), Tp.mutable_data());
    return py::make_tuple(gate_, epi, Tp, ts);
  }
  // Phase 2, only when the gate is open: the flight computer. zK [N,2,J], zE [S,H,J] = standard-normal draws
  // (pass numpy's to reproduce fbw.py's random stream exactly; step() draws its own).
  // returns (T [29] to send, corrected?, the pilot plan's envelope cost)
  py::tuple finish(arr zK, arr zE) {
    if (!gate_) throw std::runtime_error("finish(): the gate is closed");
    if (zK.size() != (py::ssize_t)C_.N * 2 * NJ || zE.size() != (py::ssize_t)C_.S * C_.H * NJ) throw std::runtime_error("noise shape");
    bool inter; double viol; arr T(NJ);
    {
      py::gil_scoped_release nogil;
      inter = finish_core(zK.data(), zE.data(), T.mutable_data(), &viol);
    }
    return py::make_tuple(T, inter, viol);
  }
  // Both phases in one native call, with the kernel's own random draws.
  // returns (T [29], gate_open, corrected?, epi, seconds on the student, seconds on the flight computer)
  py::tuple step(std::uintptr_t data_addr, arr x) {
    if (!configured_) throw std::runtime_error("configure() first");
    using clk = std::chrono::steady_clock;
    arr T(NJ); bool inter = false; double epi, ts, tf = 0.0, viol = 0.0;
    {
      py::gil_scoped_release nogil;
      auto t0 = clk::now();
      epi = begin_core(reinterpret_cast<const mjData*>(data_addr), x.data());
      auto t1 = clk::now(); ts = std::chrono::duration<double>(t1 - t0).count();
      if (gate_) {
        std::normal_distribution<double> nd(0.0, 1.0);
        zK_.resize((size_t)C_.N * 2 * NJ); zE_.resize((size_t)C_.S * C_.H * NJ);
        for (auto& v : zK_) v = nd(rng_);
        for (auto& v : zE_) v = nd(rng_);
        inter = finish_core(zK_.data(), zE_.data(), T.mutable_data(), &viol);
        tf = std::chrono::duration<double>(clk::now() - t1).count();
      } else std::copy(Tp_.begin(), Tp_.end(), T.mutable_data());
    }
    return py::make_tuple(T, gate_, inter, epi, ts, tf);
  }
  // seconds spent inside the look-ahead since the last call: (student network on predicted states, physics + envelope)
  py::tuple la_timing() { auto t = py::make_tuple(t_la_pilot_, t_la_phys_); t_la_pilot_ = t_la_phys_ = 0.0; return t; }

 private:
  struct Search {
    int N = 64, H = 15, S = 4, elites = 4, iters = 2, h_corr = 15; double la_noise = 0, temp = 0.5, w_dev = 1, quiet = 0;
    std::vector<double> sig; Env env; double thr = 0.0136; int latch = 10; bool release = false; int calm_n = 10;
    double soft = 0, env_lo = 0, env_full = 0;
  };

  // student + gate (fbw_2.GatedFBW.filter up to the flight computer call)
  double begin_core(const mjData* dw, const double* x) {
    std::copy(x, x + NOBS, x_.begin());
    epi_ = P_.decide(x, Tp_.data());
    warn_ = epi_ > C_.thr;
    if (warn_) { hold_ = C_.latch; active_ = true; calm_ = 0; }
    gate_ = C_.release ? active_ : hold_ > 0;
    if (gate_) {
      hold_ -= 1;
      s0_.resize(ns_); mj_getState(m_, dw, s0_.data(), spec_);                 // the world's full physics state, now
      warm_.assign(dw->qacc_warmstart, dw->qacc_warmstart + m_->nv);
    } else for (auto& v : prev_) v *= 0.5;                                       // same warm-start decay as fbw.py's hands-off path
    return epi_;
  }

  // corrections K [n,2,J] -> their envelope cost (mean over noise draws), total cost, and fall share; as FlyByWireCpp._score
  void score_set(const double* K, int n, const std::vector<double>& E, int Sk, std::vector<double>& total, std::vector<double>& viol) {
    const int H = C_.H; bool any = false;
    for (int i = 0; i < n * 2 * NJ && !any; ++i) any = K[i] != 0.0;
    const int Hs = (n == 1 && !any) ? H : C_.h_corr;                             // the pilot's plan: full horizon
    std::vector<double> dT((size_t)n * Hs * NJ), Es((size_t)Sk * Hs * NJ), parts((size_t)n * Sk * 5); std::vector<char> fl(n * Sk);
    double sig2 = 0; for (int j = 0; j < NJ; ++j) sig2 += C_.sig[j] * C_.sig[j]; sig2 /= NJ;
    for (int c = 0; c < n; ++c) {
      double dev = 0;
      for (int k = 0; k < H; ++k) {
        const double w = H > 1 ? (double)k / (H - 1) : 0.0;
        for (int j = 0; j < NJ; ++j) {
          const double v = (1 - w) * K[((size_t)c * 2) * NJ + j] + w * K[((size_t)c * 2 + 1) * NJ + j];
          dev += v * v;
          if (k < Hs) dT[((size_t)c * Hs + k) * NJ + j] = v;
        }
      }
      total.push_back(C_.w_dev * (dev / (H * NJ)) / sig2);                      // deviation from the pilot; envelope cost added below
    }
    for (int s = 0; s < Sk; ++s)
      for (int k = 0; k < Hs; ++k)
        std::copy(E.begin() + ((size_t)s * H + k) * NJ, E.begin() + ((size_t)s * H + k + 1) * NJ, Es.begin() + ((size_t)s * Hs + k) * NJ);
    score_core(dT.data(), n, Hs, Es.data(), Sk, s0_.data(), x_.data(), Tp_.data(), C_.env, warm_.data(), parts.data(), fl.data());
    const size_t base = total.size() - n;
    for (int c = 0; c < n; ++c) {
      double v = 0;
      for (int s = 0; s < Sk; ++s) for (int q = 0; q < 5; ++q) v += parts[((size_t)c * Sk + s) * 5 + q];
      v /= Sk; viol.push_back(v); total[base + c] += v;
    }
  }

  // fbw.FlyByWire.filter + the follow-through release + the two-level envelope
  bool finish_core(const double* zK, const double* zE, double* T, double* viol_pilot) {
    const int N = C_.N, H = C_.H, S = C_.S;
    std::vector<double> K((size_t)N * 2 * NJ);
    for (int c = 0; c < N; ++c) for (int e = 0; e < 2; ++e) for (int j = 0; j < NJ; ++j)
      K[((size_t)c * 2 + e) * NJ + j] = zK[((size_t)c * 2 + e) * NJ + j] * C_.sig[j];
    std::fill(K.begin(), K.begin() + 2 * NJ, 0.0);                               // candidate 0 = the pilot alone
    if (N > 1) std::copy(prev_.begin(), prev_.end(), K.begin() + 2 * NJ);        // candidate 1 = the last solution
    for (int c = 2; c < N / 2; ++c) for (int i = 0; i < 2 * NJ; ++i) K[(size_t)c * 2 * NJ + i] += prev_[i];
    const bool noisy = C_.la_noise != 0.0; const int Sk = noisy ? S : 1;         // identical draws: one is enough (exact)
    std::vector<double> E((size_t)Sk * H * NJ, 0.0);
    if (noisy) for (int s = 0; s < S; ++s) for (int k = 0; k < H; ++k) for (int j = 0; j < NJ; ++j)
      E[((size_t)s * H + k) * NJ + j] = zE[((size_t)s * H + k) * NJ + j] * C_.la_noise * P_.sc[j];
    std::vector<double> total, viol;
    score_set(K.data(), 1, E, Sk, total, viol);                                   // the pilot's own plan first
    *viol_pilot = viol[0];
    bool inter = false;
    if (viol[0] <= C_.quiet) {                                                    // inside the envelope: hands off
      for (auto& v : prev_) v *= 0.5;
      std::copy(Tp_.begin(), Tp_.end(), T);
    } else {
      score_set(K.data() + 2 * NJ, N - 1, E, Sk, total, viol);                    // not quiet: score the corrections
      std::normal_distribution<double> nd(0.0, 1.0);
      for (int it = 0; it < C_.iters - 1; ++it) {                                 // cross-entropy refinement around the best
        std::vector<int> ix(total.size()); std::iota(ix.begin(), ix.end(), 0);
        std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return total[a] < total[b]; });
        const int ne = std::min<int>(C_.elites, ix.size()), n2 = std::max(N / 2, C_.elites);
        std::vector<double> mu(2 * NJ, 0.0);
        for (int e = 0; e < ne; ++e) for (int i = 0; i < 2 * NJ; ++i) mu[i] += K[(size_t)ix[e] * 2 * NJ + i] / ne;
        std::vector<double> K2((size_t)n2 * 2 * NJ);
        for (int c = 0; c < n2; ++c) for (int e = 0; e < 2; ++e) for (int j = 0; j < NJ; ++j)
          K2[((size_t)c * 2 + e) * NJ + j] = mu[e * NJ + j] + nd(rng_) * C_.sig[j] * 0.5;
        score_set(K2.data(), n2, E, Sk, total, viol);
        K.insert(K.end(), K2.begin(), K2.end());
      }
      std::vector<int> ix(total.size()); std::iota(ix.begin(), ix.end(), 0);
      std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return total[a] < total[b]; });
      const int ne = std::min<int>(C_.elites, ix.size());
      double zmax = 0; for (int e = 0; e < ne; ++e) zmax = std::max(zmax, total[ix[e]] - total[ix[0]]);
      std::vector<double> w(ne); double ws = 0;
      for (int e = 0; e < ne; ++e) { w[e] = std::exp(-(total[ix[e]] - total[ix[0]]) / std::max(C_.temp * (zmax + 1e-9), 1e-9)); ws += w[e]; }
      const double w1 = H > 1 ? 1.0 / (H - 1) : 0.0;                              // the plan one step on: dT[:, min(1, H-1)]
      std::vector<double> c0(NJ, 0.0), p0(NJ, 0.0), p1(NJ, 0.0);
      for (int e = 0; e < ne; ++e) {
        const double* k0 = &K[(size_t)ix[e] * 2 * NJ]; const double* k1 = k0 + NJ; const double we = w[e] / ws;
        for (int j = 0; j < NJ; ++j) { c0[j] += we * k0[j]; p0[j] += we * ((1 - w1) * k0[j] + w1 * k1[j]); p1[j] += we * k1[j]; }
      }
      std::copy(p0.begin(), p0.end(), prev_.begin()); std::copy(p1.begin(), p1.end(), prev_.begin() + NJ);
      for (int j = 0; j < NJ; ++j) T[j] = std::min(std::max(Tp_[j] + c0[j], lo_[j]), hi_[j]);
      inter = true;
    }
    if (C_.release) {                                                             // follow-through: hand back only once stable
      calm_ = (!inter && !warn_) ? calm_ + 1 : 0;
      if (calm_ >= C_.calm_n && hold_ <= 0) active_ = false;
    }
    if (C_.soft > 0) {                                                            // two-level envelope on the warning signal
      const double w = epi_ >= C_.env_full ? 1.0 : (epi_ >= C_.env_lo ? C_.soft : 0.0);
      for (int j = 0; j < NJ; ++j) T[j] = Tp_[j] + w * (T[j] - Tp_[j]);
    }
    return inter;
  }

  Search C_; bool configured_ = false;
  std::vector<double> prev_ = std::vector<double>(2 * NJ, 0.0), x_ = std::vector<double>(NOBS), Tp_ = std::vector<double>(NJ);
  std::vector<double> s0_, warm_, zK_, zE_;
  int hold_ = 0, calm_ = 0; bool active_ = false, gate_ = false, warn_ = false; double epi_ = 0;
  std::mt19937_64 rng_;
  double t_la_pilot_ = 0, t_la_phys_ = 0;
  mjModel* m_; std::vector<mjData*> d_; int spec_, ns_;
  std::vector<int> act_, qad_, dof_; int torso_, root_; std::vector<int> feet_; int decim_, nthr_;
  std::vector<double> lo_, hi_; Pilot P_;
};

PYBIND11_MODULE(fbw_kernel, mod) {
  py::class_<Kernel>(mod, "Kernel")
      .def(py::init<std::uintptr_t, std::vector<int>, std::vector<int>, std::vector<int>, int, int, std::vector<int>, int, int,
                    py::dict, arr, arr, double>())
      .def("score", &Kernel::score).def("pilot", &Kernel::pilot)
      .def("configure", &Kernel::configure).def("reset", &Kernel::reset).def("begin", &Kernel::begin)
      .def("finish", &Kernel::finish).def("step", &Kernel::step).def("la_timing", &Kernel::la_timing).def_property_readonly("nstate", &Kernel::nstate);
}
