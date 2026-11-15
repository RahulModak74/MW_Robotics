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
#include <random>
#include <memory>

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
  // X [B, 349] (double) -> joint targets [B, 29] (double)
  void run(const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>& X, double* out) const {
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
    MatF mu = lin(h, mean);
    for (Eigen::Index b = 0; b < B; ++b)
      for (int j = 0; j < NJ; ++j) {
        float a = mu(b, j) * ys[j] + ym[j];
        out[b * NJ + j] = off[j] + sc[j] * (double)a;
      }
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

  struct Cfg { double w_fall, w_cp, w_up, w_z, w_spin, cp_tol, up_min, z_min, spin_max; bool fall, keep_warm; };
  static Cfg read_cfg(py::dict cfg) {
    Cfg c;
    c.w_fall = cfg["w_fall"].cast<double>(); c.w_cp = cfg["w_cp"].cast<double>(); c.w_up = cfg["w_up"].cast<double>();
    c.w_z = cfg["w_z"].cast<double>(); c.w_spin = cfg["w_spin"].cast<double>(); c.cp_tol = cfg["cp_tol"].cast<double>();
    c.up_min = cfg["up_min"].cast<double>(); c.z_min = cfg["z_min"].cast<double>(); c.spin_max = cfg["spin_max"].cast<double>();
    c.fall = cfg["fall"].cast<int>() != 0;
    // keep_warm = 1: carry MuJoCo's solver warm start along each rollout, seeded from the world's (as the world itself steps);
    // keep_warm = 0: zero it at every control step, exactly as mujoco.rollout() does in fbw.py.
    c.keep_warm = cfg.contains("keep_warm") && cfg["keep_warm"].cast<int>() != 0;
    return c;
  }

  // dT [n,H,J] corrections, E [S,H,J] noise, s0 [ns], x [349], T_pilot [J], cfg dict.
  // returns parts [B,5] (per rollout b = candidate b/S, draw b%S) and fallen [B].
  py::tuple score(arr dT, arr E, arr s0, arr x, arr Tp0, py::dict cfg, arr warm0) {
    const int n = dT.shape(0), H = dT.shape(1), S = E.shape(0), B = n * S;
    arr parts({(py::ssize_t)B, (py::ssize_t)5});
    py::array_t<bool> fallen(B);
    core(dT.data(), n, H, E.data(), S, s0.data(), x.data(), Tp0.data(), read_cfg(cfg), warm0.data(), parts.mutable_data(), fallen.mutable_data());
    return py::make_tuple(parts, fallen);
  }

 private:
  // The look-ahead. dTp [n,H,J], Ep [S,H,J] -> pp [B,5] (zeroed here), fp [B]. GIL is released inside.
  void core(const double* dTp, int n, int H, const double* Ep, int S, const double* s0, const double* x, const double* Tp0,
            const Cfg& cf, const double* warm0, double* pp, bool* fp) {
    const int B = n * S;
    const double w_fall = cf.w_fall, w_cp = cf.w_cp, w_up = cf.w_up, w_z = cf.w_z, w_spin = cf.w_spin, cp_tol = cf.cp_tol,
                 up_min = cf.up_min, z_min = cf.z_min, spin_max = cf.spin_max;
    const bool fall = cf.fall, keep_warm = cf.keep_warm;
    const int nv = m_->nv;
    std::vector<double> warm(keep_warm ? B * (size_t)nv : 0);
    if (keep_warm) for (int b = 0; b < B; ++b) std::copy(warm0, warm0 + nv, warm.begin() + b * (size_t)nv);
    std::vector<double> st(B * (size_t)ns_), X(B * (size_t)NOBS), Tp(B * (size_t)NJ), Ts(B * (size_t)NJ);
    for (int b = 0; b < B; ++b) {
      std::copy(s0, s0 + ns_, st.begin() + b * (size_t)ns_);
      std::copy(x, x + NOBS, X.begin() + b * (size_t)NOBS);
    }
    std::fill(pp, pp + B * 5, 0.0); std::fill(fp, fp + B, false);
    std::vector<char> stop(B, 0);
    std::vector<int> live; std::vector<double> Xl;
    const int nq = m_->nq;
    {
      py::gil_scoped_release nogil;
      for (int k = 0; k < H; ++k) {
        // ---- pilot on every live rollout (k = 0: the pilot's command now)
        live.clear();
        for (int b = 0; b < B; ++b) if (!stop[b]) live.push_back(b);
        if (live.empty()) break;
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
            fp[b] = true;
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
      }
    }
  }

 public:
  // ===================================================================== the whole filter, natively (FlyByWire.filter)
  // configure_filter: H, h_corr, N, S, iters, elites, temp, quiet, w_dev, la_noise, seed; sig [J]; envelope cfg as for score().
  void configure_filter(py::dict f, arr sig, py::dict cfg) {
    F_.H = f["H"].cast<int>(); F_.h_corr = f["h_corr"].cast<int>(); F_.N = f["N"].cast<int>(); F_.S = f["S"].cast<int>();
    F_.iters = f["iters"].cast<int>(); F_.elites = f["elites"].cast<int>(); F_.temp = f["temp"].cast<double>();
    F_.quiet = f["quiet"].cast<double>(); F_.w_dev = f["w_dev"].cast<double>(); F_.la_noise = f["la_noise"].cast<double>();
    F_.sig.assign(sig.data(), sig.data() + NJ); F_.cfg = read_cfg(cfg);
    rng_.seed((uint64_t)f["seed"].cast<long>()); prev_.assign(2 * NJ, 0.0); F_.ok = true;
  }
  void reset() { std::fill(prev_.begin(), prev_.end(), 0.0); }
  arr prev() const { arr a(std::vector<py::ssize_t>{2, (py::ssize_t)NJ}); std::copy(prev_.begin(), prev_.end(), a.mutable_data()); return a; }

  // filter(world MjData address, x [349], T_pilot [J], K [N,2,J] or None, E [S,H,J] or None)
  //  -> (T_sent [J], intervened, stats dict). K / E None = drawn here (internal RNG); given = used as they are (parity tests).
  py::tuple filter(std::uintptr_t data_addr, arr x, arr Tp, py::object Kobj, py::object Eobj) {
    if (!F_.ok) throw std::runtime_error("configure_filter first");
    const mjData* dw = reinterpret_cast<const mjData*>(data_addr);
    const int J = NJ, H = F_.H, N = F_.N, S = F_.S;
    std::vector<double> s0(ns_); mj_getState(m_, const_cast<mjData*>(dw), s0.data(), spec_);   // mj_getState only reads
    std::vector<double> warm0(m_->nv); std::copy(dw->qacc_warmstart, dw->qacc_warmstart + m_->nv, warm0.begin());
    std::normal_distribution<double> nd(0.0, 1.0);
    // candidates K [N,2,J]
    std::vector<double> K((size_t)N * 2 * J);
    if (!Kobj.is_none()) { arr Ka = Kobj.cast<arr>(); std::copy(Ka.data(), Ka.data() + K.size(), K.begin()); }
    else {
      for (int i = 0; i < N; ++i) for (int e = 0; e < 2; ++e) for (int j = 0; j < J; ++j) K[((size_t)i * 2 + e) * J + j] = nd(rng_) * F_.sig[j];
      for (int e = 0; e < 2; ++e) for (int j = 0; j < J; ++j) {
        K[(size_t)(0 * 2 + e) * J + j] = 0.0;               // candidate 0 = the pilot alone
        K[(size_t)(1 * 2 + e) * J + j] = prev_[e * J + j];  // candidate 1 = the last solution
      }
      for (int i = 2; i < N / 2; ++i) for (int e = 0; e < 2; ++e) for (int j = 0; j < J; ++j) K[((size_t)i * 2 + e) * J + j] += prev_[e * J + j];
    }
    // actuator noise draws E [S,H,J] (same for every candidate)
    std::vector<double> E((size_t)S * H * J);
    if (!Eobj.is_none()) { arr Ea = Eobj.cast<arr>(); std::copy(Ea.data(), Ea.data() + E.size(), E.begin()); }
    else for (auto& v : E) v = nd(rng_) * F_.la_noise;
    if (Eobj.is_none()) for (int sI = 0; sI < S; ++sI) for (int k = 0; k < H; ++k) for (int j = 0; j < J; ++j) E[((size_t)sI * H + k) * J + j] *= P_.sc[j];
    bool noiseless = true; for (double v : E) if (v != 0.0) { noiseless = false; break; }
    const int Sk = noiseless ? 1 : S;                                  // identical draws: one is enough (exact)
    const double* Tpp = Tp.data(); const double* xp = x.data();

    std::vector<double> total, viol, pfall, dTall;                    // candidates scored so far; dT [n,H,J]
    std::vector<double> parts0;
    auto interp_dT = [&](const double* Kc, int n, std::vector<double>& dT) {   // dT = (1-w) K0 + w K1, w = linspace(0,1,H)
      dT.assign((size_t)n * H * J, 0.0);
      for (int i = 0; i < n; ++i) for (int k = 0; k < H; ++k) {
        const double w = H > 1 ? (double)k / (H - 1) : 0.0;
        for (int j = 0; j < J; ++j) dT[((size_t)i * H + k) * J + j] = (1 - w) * Kc[(size_t)i * 2 * J + j] + w * Kc[((size_t)i * 2 + 1) * J + j];
      }
    };
    std::vector<double> parts, dev; std::vector<char> fl;
    auto score_set = [&](const double* Kc, int n, bool pilot_plan, std::vector<double>& tot, std::vector<double>& vi, std::vector<double>& pf,
                         std::vector<double>& dT, std::vector<double>* partsOut) {
      interp_dT(Kc, n, dT);
      const int Hs = pilot_plan ? H : std::min(F_.h_corr, H);
      std::vector<double> dTs((size_t)n * Hs * J), Es((size_t)Sk * Hs * J);
      for (int i = 0; i < n; ++i) for (int k = 0; k < Hs; ++k) std::copy(&dT[((size_t)i * H + k) * J], &dT[((size_t)i * H + k) * J] + J, &dTs[((size_t)i * Hs + k) * J]);
      for (int sI = 0; sI < Sk; ++sI) for (int k = 0; k < Hs; ++k) std::copy(&E[((size_t)sI * H + k) * J], &E[((size_t)sI * H + k) * J] + J, &Es[((size_t)sI * Hs + k) * J]);
      const int B = n * Sk; std::vector<double> pp((size_t)B * 5); std::unique_ptr<bool[]> fp(new bool[B]);
      core(dTs.data(), n, Hs, Es.data(), Sk, s0.data(), xp, Tpp, F_.cfg, warm0.data(), pp.data(), fp.get());
      tot.resize(n); vi.resize(n); pf.resize(n);
      double sig2 = 0; for (int j = 0; j < J; ++j) sig2 += F_.sig[j] * F_.sig[j]; sig2 /= J;
      if (partsOut) partsOut->assign((size_t)n * 5, 0.0);
      for (int i = 0; i < n; ++i) {
        double v = 0, f = 0;
        for (int sI = 0; sI < Sk; ++sI) { const int b = i * Sk + sI; for (int q = 0; q < 5; ++q) { v += pp[(size_t)b * 5 + q]; if (partsOut) (*partsOut)[i * 5 + q] += pp[(size_t)b * 5 + q] / Sk; } f += fp[b] ? 1.0 : 0.0; }
        vi[i] = v / Sk; pf[i] = f / Sk;
        double dv = 0; for (size_t q = 0; q < (size_t)H * J; ++q) dv += dT[(size_t)i * H * J + q] * dT[(size_t)i * H * J + q];
        tot[i] = vi[i] + F_.w_dev * (dv / ((double)H * J) / sig2);
      }
    };

    // 1. the pilot's own plan first (candidate 0, zero correction)
    std::vector<double> t0, v0, p0, d0;
    score_set(K.data(), 1, true, t0, v0, p0, d0, &parts0);
    py::dict stats; stats["pred_viol_pilot"] = v0[0]; stats["pfall"] = p0[0]; stats["parts"] = std::vector<double>(parts0.begin(), parts0.begin() + 5);
    if (v0[0] <= F_.quiet) {                                           // on the manifold: hands off
      for (auto& v : prev_) v *= 0.5;
      stats["pred_viol_sent"] = v0[0]; stats["dev"] = 0.0; stats["pfall_best"] = p0[0];
      arr out({(py::ssize_t)J}); std::copy(Tpp, Tpp + J, out.mutable_data());
      return py::make_tuple(out, false, stats);
    }
    // 2. not quiet: score the corrections
    std::vector<double> t1, v1, p1, d1;
    score_set(K.data() + 2 * J, N - 1, false, t1, v1, p1, d1, nullptr);
    total = t0; total.insert(total.end(), t1.begin(), t1.end()); viol = v0; viol.insert(viol.end(), v1.begin(), v1.end());
    pfall = p0; pfall.insert(pfall.end(), p1.begin(), p1.end()); dTall = d0; dTall.insert(dTall.end(), d1.begin(), d1.end());
    auto argsort = [&](const std::vector<double>& v, int k) {
      std::vector<int> idx(v.size()); for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; }); idx.resize(std::min<size_t>(k, idx.size())); return idx;
    };
    for (int it = 1; it < F_.iters; ++it) {                            // cross-entropy refinement around the best candidates
      auto el = argsort(total, F_.elites);
      const int n2 = std::max(N / 2, F_.elites), nc = (int)total.size();
      std::vector<double> mu(2 * J, 0.0), K2((size_t)n2 * 2 * J);
      for (int i : el) for (int q = 0; q < 2 * J; ++q) mu[q] += K[(size_t)i * 2 * J + q] / el.size();
      for (int i = 0; i < n2; ++i) for (int e = 0; e < 2; ++e) for (int j = 0; j < J; ++j) K2[((size_t)i * 2 + e) * J + j] = mu[e * J + j] + nd(rng_) * F_.sig[j] * 0.5;
      std::vector<double> t2, v2, p2, d2; score_set(K2.data(), n2, false, t2, v2, p2, d2, nullptr);
      K.insert(K.end(), K2.begin(), K2.end()); total.insert(total.end(), t2.begin(), t2.end()); viol.insert(viol.end(), v2.begin(), v2.end());
      pfall.insert(pfall.end(), p2.begin(), p2.end()); dTall.insert(dTall.end(), d2.begin(), d2.end()); (void)nc;
    }
    stats["pfall_best"] = *std::min_element(pfall.begin(), pfall.end());
    // 3. blend only the best few (MPPI over elites)
    auto el = argsort(total, F_.elites);
    const int nc = (int)total.size();
    std::vector<double> wts(nc, 0.0); double tmin = total[el[0]], zmax = 0;
    for (int i : el) zmax = std::max(zmax, total[i] - tmin);
    double ws = 0; for (int i : el) { wts[i] = std::exp(-(total[i] - tmin) / std::max(F_.temp * (zmax + 1e-9), 1e-9)); ws += wts[i]; }
    for (auto& w : wts) w /= ws;
    std::vector<double> corr0(J, 0.0), c1(J, 0.0), k1(J, 0.0); double vs = 0;
    for (int i = 0; i < nc; ++i) {
      if (wts[i] == 0.0) continue;
      for (int j = 0; j < J; ++j) {
        corr0[j] += wts[i] * dTall[((size_t)i * H + 0) * J + j]; c1[j] += wts[i] * dTall[((size_t)i * H + std::min(1, H - 1)) * J + j];
        k1[j] += wts[i] * K[((size_t)i * 2 + 1) * J + j];
      }
      vs += wts[i] * viol[i];
    }
    for (int j = 0; j < J; ++j) { prev_[j] = c1[j]; prev_[J + j] = k1[j]; }
    double devm = 0; for (int j = 0; j < J; ++j) devm += std::fabs(corr0[j]); devm /= J;
    stats["pred_viol_sent"] = vs; stats["dev"] = devm;
    arr out({(py::ssize_t)J}); double* o = out.mutable_data();
    for (int j = 0; j < J; ++j) o[j] = std::min(std::max(Tpp[j] + corr0[j], lo_[j]), hi_[j]);
    return py::make_tuple(out, true, stats);
  }
 private:
  mjModel* m_; std::vector<mjData*> d_; int spec_, ns_;
  std::vector<int> act_, qad_, dof_; int torso_, root_; std::vector<int> feet_; int decim_, nthr_;
  std::vector<double> lo_, hi_; Pilot P_;
  struct FCfg { int H = 20, h_corr = 20, N = 64, S = 4, iters = 1, elites = 4; double temp = 0.5, quiet = 0, w_dev = 1, la_noise = 0; std::vector<double> sig; Cfg cfg{}; bool ok = false; } F_;
  std::vector<double> prev_; std::mt19937_64 rng_;
};

PYBIND11_MODULE(fbw_kernel, mod) {
  py::class_<Kernel>(mod, "Kernel")
      .def(py::init<std::uintptr_t, std::vector<int>, std::vector<int>, std::vector<int>, int, int, std::vector<int>, int, int,
                    py::dict, arr, arr, double>())
      .def("score", &Kernel::score).def("configure_filter", &Kernel::configure_filter).def("filter", &Kernel::filter)
      .def("reset", &Kernel::reset).def("prev", &Kernel::prev).def("pilot", &Kernel::pilot).def_property_readonly("nstate", &Kernel::nstate);
}
