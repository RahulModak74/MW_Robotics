"""pm_explore.py - print what the G1 tracker consumes/produces (one reset + 3 steps), then exit."""
import sys, pm_launch                                         # pm_launch patches the Fabric strategy on import
from protomotions.agents.evaluators.base_evaluator import BaseEvaluator


def explore(self):
    self.agent.eval()
    obs, _ = self.env.reset(None)
    self.agent.pre_collect_step(0)
    obs = self.agent.add_agent_info_to_obs(obs)
    obs_td = self.agent.obs_dict_to_tensordict(obs)
    print("OBS KEYS:")
    for k in obs_td.keys(True, True):
        v = obs_td[k]
        print(f"  {str(k):55s} {tuple(v.shape)} {v.dtype}")
    print("ACTOR input keys:", getattr(self.agent.model, "in_keys", None) or getattr(getattr(self.agent.model, "_actor", None), "in_keys", None))
    for t in range(3):
        a = self._policy_action(obs_td)
        print(f"step {t}: action shape {tuple(a.shape)} range [{float(a.min()):.2f}, {float(a.max()):.2f}]")
        _, _, dones, _, _ = self.env.step(a)
        obs, _ = self.env.reset(dones.nonzero(as_tuple=False).squeeze(-1))
        obs = self.agent.add_agent_info_to_obs(obs)
        obs_td = self.agent.obs_dict_to_tensordict(obs)
    print("env attrs:", [n for n in dir(self.env) if any(s in n for s in ("motion", "time", "dt", "decimation", "max_episode"))][:25])


BaseEvaluator.simple_test_policy = explore
if __name__ == "__main__":
    from protomotions.inference_agent import main
    main()
