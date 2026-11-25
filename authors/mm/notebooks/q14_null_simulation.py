# %% [markdown]
# # Q14 — Why is the null Q* always ~0.38?
# Simulation with the same estimator as Q14: exact maximum signed modularity (Rubinov & Sporns
# 2011) over all partitions of 10 nodes.
# 1. Pure noise of different amplitudes (the circular-shift null is close to this: correlations ~0).
# 2. Noise + a shared positive correlation (a "global mode", as in real spike-count correlations).
# 3. Noise + two true modules, with and without a shared positive correlation.

# %%
import matplotlib.pyplot as plt
import numpy as np

from con2phys.population import max_signed_modularity
from con2phys.report import save_figure

N, REPS = 10, 60
rng = np.random.default_rng(0)


def sym_noise(sd):
    a = np.triu(rng.normal(0, sd, (N, N)), 1)
    return a + a.T


def q_star(make):
    return np.array([max_signed_modularity(make())[0] for _ in range(REPS)])


# %%
noise_sd = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
q_noise = [q_star(lambda s=s: sym_noise(s)) for s in noise_sd]
offsets = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
off = 1 - np.eye(N)
q_offset = [q_star(lambda c=c: sym_noise(0.03) + c * off) for c in offsets]
blocks = np.kron(np.eye(2), np.ones((5, 5))) * 0.05
np.fill_diagonal(blocks, 0)
q_mod = q_star(lambda: sym_noise(0.03) + blocks)
q_mod_off = q_star(lambda: sym_noise(0.03) + blocks + 0.05 * off)
for s, q in zip(noise_sd, q_noise):
    print(f"pure noise SD {s}: Q* {q.mean():.3f} ± {q.std():.3f}")
for c, q in zip(offsets, q_offset):
    print(f"noise 0.03 + shared r {c}: Q* {q.mean():.3f}")
print(f"two modules (within r 0.05): {q_mod.mean():.3f}; + shared r 0.05: {q_mod_off.mean():.3f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].errorbar(noise_sd, [q.mean() for q in q_noise], [q.std() for q in q_noise], fmt="o-")
axes[0].set(xscale="log", ylim=(0, 0.6), xlabel="noise SD of correlations", ylabel="max Q*", title="pure noise: Q* does not depend on scale")
axes[1].errorbar(offsets, [q.mean() for q in q_offset], [q.std() for q in q_offset], fmt="o-")
axes[1].set(ylim=(0, 0.6), xlabel="shared positive correlation", title="noise SD 0.03 + global positive mode")
axes[2].bar(["noise", "2 modules", "2 modules\n+ shared 0.05"], [q_offset[0].mean(), q_mod.mean(), q_mod_off.mean()],
            yerr=[q_offset[0].std(), q_mod.std(), q_mod_off.std()], color=["0.6", "C0", "C1"])
axes[2].set(ylim=(0, 0.6), title="true modules do not beat noise at N = 10")
for ax in axes:
    ax.axhline(0.38, color="k", ls=":", lw=0.8)
fig.tight_layout()
save_figure(fig, "q14_null_simulation")
