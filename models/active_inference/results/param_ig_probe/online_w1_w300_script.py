import numpy as np, jax, jax.numpy as jnp, collections
from active_inference.config import make_config
from active_inference.train import make_env, train
from active_inference.agent import get_posterior_state
from active_inference.efe.core import ensemble_input
from active_inference.efe.param_ig import param_ig_from_prediction
for w in (1.0, 300.0):
    config=make_config("bandit","terms_param", seed=0, efe={"param_weight": w})
    env=make_env(config); k=env.k
    pulls=collections.Counter(); per_round=[]; cur=[collections.Counter()]
    def cb(tran):
        if tran["is_first"] and sum(cur[0].values())>0:
            per_round.append(dict(cur[0])); cur[0]=collections.Counter()
        if not tran["is_last"]:
            a=int(np.argmax(tran["action"])); pulls[a]+=1; cur[0][a]+=1
    agent=train(env, config, callbacks=[cb]); per_round.append(dict(cur[0]))
    key=jax.random.PRNGKey(0); zero=jnp.zeros(k)
    st=get_posterior_state(agent, agent.rssm.initial(), zero, {"value": jnp.zeros(1)}, key, is_first=True)
    b=[float(param_ig_from_prediction("bald_cat", agent.ensemble.predict(ensemble_input(agent.rssm, st, zero.at[a].set(1.0)), key), key)) for a in range(k)]
    print(f"\n== param_weight {w}: μ={list(env.means)}, σ={list(env.stds)}")
    print("  合計の回数     ", [pulls[a] for a in range(k)])
    for i,r in enumerate(per_round):
        if i in (0,1,2,3,5,10,15,20,25,29): print(f"  エピソード {i+1:2d}  ", [r.get(a,0) for a in range(k)])
    print("  学習後の bald_cat", [round(x,4) for x in b], " ×重み", [round(x*w,3) for x in b])
