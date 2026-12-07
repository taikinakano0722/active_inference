import numpy as np, jax, jax.numpy as jnp, math
from active_inference.experiments import param_ig_probe as P
from active_inference.config import make_config
from active_inference.train import make_env, train
from active_inference.agent import get_posterior_state
from active_inference.efe.core import ensemble_input
from active_inference.efe.param_ig import param_ig_from_prediction
for seed in (0, 1):
    counts=[0,5,20,75,300]; cba=list(np.roll(counts, seed)); k=5
    cfg=dict(seed=seed, n_rounds=1, random_episodes=4, run={"pretrain":"scripted","eval_episodes":0}, env={"bandit":{"stds":[0.5]*5}})
    config=make_config("bandit","terms_param",**cfg); env=make_env(config)
    P._patch_scripted_policy(P._schedule(cba, np.random.default_rng(seed)), k)
    agent=train(env, config)
    rng=np.random.default_rng(7); key=jax.random.PRNGKey(7); zero=jnp.zeros(k)
    def bald(st,a):
        return float(param_ig_from_prediction("bald_cat", agent.ensemble.predict(ensemble_input(agent.rssm, st, zero.at[a].set(1.0)), key), key))
    # 学習データと同じ分布の行動列（回数の比で引く）と、一様な行動列の 2 通りで 100 回進める
    for name, probs in (("学習と同じ比", np.array(cba)/sum(cba)), ("一様", np.full(k, 0.2))):
        st=get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)
        print(f"\nseed {seed} / 行動列: {name}   回数 {cba}")
        for t in range(100):
            if t in (0, 1, 5, 20, 50, 99):
                v=[bald(st,a) for a in range(k)]
                print(f"  t={t:3d}  " + " ".join(f"{x:.4f}" for x in v) + f"   未試行の腕 {v[int(np.argmin(cba))]:.4f} / 最大 {max(v):.4f} (腕 {int(np.argmax(v))})")
            a=int(rng.choice(k, p=probs)); r=env.means[a]+0.5*rng.standard_normal()
            st=get_posterior_state(agent, st, zero.at[a].set(1.0), {"value": jnp.asarray([r], jnp.float32)}, jax.random.fold_in(key, t+1), is_first=False)
