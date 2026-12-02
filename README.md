# Ray-Robotics-Reinforcement-Learning
Leveraging the combined forces of the Gymnasium API and MuJoCo simulator to perform experiments and benchmark DRL SOTA algorithms on Robotic scenarios using the highly scalable and distributed Ray API.

## Research overview

R3L combines the Gymnasium API, the MuJoCo simulator, Ray RLlib, and Stable-Baselines3 to train and evaluate deep reinforcement learning algorithms on simulated robot manipulation. This README reports the research we carried out with it on the Fetch tasks, in the order in which we carried it out:

1. **[Choosing the algorithm](#1-why-sac--her-rather-than-ppo).** With a sparse reward, PPO did not learn pick-and-place, whereas SAC with Hindsight Experience Replay (SAC + HER) solved 46 of 100 new layouts.
2. **[Measuring how the difficulty increases](#2-how-does-the-difficulty-increase-from-reaching-to-pick-and-place).** Evaluated on the layouts it was trained on, SAC + HER succeeded in 100% of reaching episodes, 87% of pushing episodes, 100% of pick-and-place episodes with one repeated layout, and 46% of pick-and-place episodes with varying layouts.
3. **[Testing generalisation](#3-does-a-policy-that-masters-its-layouts-work-on-other-layouts).** The policy that mastered one layout solved only 5 of 100 new layouts. The policy trained on varying layouts solved 46, but almost only those whose goal lies on the table: it learned to push the block, not to lift it.
4. **[Proposing the next step](#4-next-step-sharing-policies-between-specialised-agents-with-mosaic).** Specialised policies learn quickly but do not transfer, and a single general policy learns slowly. This motivates applying MOSAIC, which shares and composes policies between specialised agents, to SAC + HER.

Jump to [Installation](#installation), [What we tested and found](#what-we-tested-and-found), or [Reproducing the figures](#reproducing-the-figures).

# Installation
The present repository uses MuJoCo physics simulator engine as its simulation backend. We updated the repository from using MuJoCo210 to the newer version 2.3.3. Additionaly we have created .yml configuration files for each of the platforms we support, in order to make easier the instalation process. Currently the supported platforms are the following:
1. `Linux`
2. `Linux-Server`
3. `Windows11 through WSL2`

The steps for installing R3L API to your working environment are the following:
1. MuJoCo's rendering capabilities are based on the following backends : glfw, osmesa, egl. It is important to make sure that these backends are installed in your system. You can install them by running the following command on the terminal: `sudo apt-get install libglfw3 libglew2.0 libgl1-mesa-glx libosmesa6`. In case you have to use osmesa as a backend and you are facing issues **it is recomended to install the dev version :** `sudo apt-get install libosmesa6-dev`
2. Clone the R3L repository by running the following command on the terminal: `git clone https://github.com/ChristosPeridis/R3L.git`
3. Navigate to the project's folder by running `cd R3L`
4. Based on the platform that you are working on select the approprate .yml file and create the custom conda environment by running the following command: `conda env create -f <your_platform>-environment.yml`

For more advanced experiments you work with the [Gymnasium-Robotics-R3L](https://github.com/ChristosPeridis/Gymnasium-Robotics-R3L/tree/main) which is an extension of the R3L API which facilitates more challenging robotics environments. You can install Gymnasium-Robotics-R3L to your R3L conda environment by following the instraction found [here](https://github.com/ChristosPeridis/Gymnasium-Robotics-R3L/tree/main).
  
> **Note:** Because glfw is not working in headless environments and osmesa is running on CPU and not GPU, we recomend to use egl backend. The WSL2 environments have been tested and currently support only osmesa backend, hence all the processing is happening on the CPU.
>
> **Note:** To run R3L on a WSL2 system you will need to install the WSL2 Ubuntu 20.04.06 LTS, which is the version currently supportd by the R3L API. Relative works have been contactd to suppurt WSL2 Ubuntu 22.04 LTS, however it is still on beta stage.
> 
> **Note:** The code on the present repository is using the latest MuJoCo python bindings from DeepMind as supose to the original MuJoCo_Py bindings from OpenAI. This is done so to decrease the installation difficulty since the original MuJoCo_Py bindings have been tested and proven to be difficult and time-consuming to setup. The configuration can go wrong very easily. Different version of MuJoCo simulator support different versions of MuJoCo_Py bindings and specific versions of MuJoCo_Py bindings require specific builds of Python done by specific gcc compilers.

> **Clarification:** OSMesa uses the CPU to render images from the simulation. The device used to train the model is configured separately.

# What we tested and found

We used the Fetch tasks to study how a simulated robot arm learns to reach a target, push a block, and pick up a block and place it at a target. MuJoCo simulates the effect of each action, and Gymnasium reports the resulting observation and reward to the learning algorithm. A layout is the starting position of the block together with the position of the goal. Unless stated otherwise, the robot received a sparse reward: −1 for every step on which the goal was not reached, and 0 otherwise. In other words, the reward tells the robot whether it has succeeded, but not how close it came.

Each of the four steps summarised above answers the question raised by the previous one. A policy is the trained model that chooses the robot's actions. Figure 1 compares the algorithms, Figures 2 to 4 show the difficulty of the four tasks, Figure 5 tests generalisation, and the results lead to the proposal to apply MOSAIC to SAC + HER.

## 1. Why SAC + HER rather than PPO?

We first trained Proximal Policy Optimization (PPO) on pick-and-place with varying layouts, using Ray's reinforcement learning library (RLlib). PPO is on-policy, which means that it learns only from the episodes collected with its current policy. With a sparse reward, it therefore receives a learning signal only from the rare episodes in which the block happens to reach the goal. We then trained Soft Actor-Critic (SAC) with Hindsight Experience Replay (HER). SAC is off-policy and keeps past episodes in a replay buffer. More specifically, HER replays a missed episode as if the position that the block actually reached had been the goal, so that every episode also provides examples of success.

![PPO and SAC + HER on pick-and-place with varying layouts](./docs/figures/ppo_vs_sac_her.png)

*Figure 1. Pick-and-place with varying layouts. (a) Share of training steps on which the block was at the goal, computed from the logged episode reward of the sparse-reward runs. (b) Success of the saved policies on the same 100 new layouts, with 95% Wilson confidence intervals; the dashed line shows how often the layout is already solved when the arm does not move.*

Both logs record the mean episode reward, and with the sparse reward one plus the mean reward per step equals the share of steps on which the block was at the goal. Figure 1a compares the two algorithms on this quantity. PPO never exceeded 8% in its 512,000 steps and ended at 4%. At the same number of steps, SAC + HER had reached 14%, with a training success rate of 20%, and it reached 30% by the end of its recorded output. Figure 1b evaluates the saved policies on the same 100 new layouts. The sparse-reward PPO policy succeeded in 2 of them. Two further PPO runs, which received a dense reward (the negative distance between the block and the goal) for 2.56 million steps, succeeded in 3 each, the same number as an arm that does not move. The SAC + HER policy succeeded in 46.

The comparison is not fully controlled. The PPO runs used episodes of 100 steps, whereas the SAC + HER runs used Stable-Baselines3 (SB3) with episodes of 50 steps, and each configuration was trained once. The longer episodes favour PPO, because it had twice as many steps to complete the task. Since we did not train SAC without HER, the comparison also cannot separate the contribution of SAC from that of HER. What it does show is that PPO, as configured here, did not learn pick-and-place with either reward, whereas SAC + HER did. For that reason, all the following experiments use SAC + HER.

## 2. How does the difficulty increase from reaching to pick-and-place?

We trained SAC + HER on four tasks, ordered by how much the robot must do: move the gripper to a target, push a block across the table to a target, and pick up and place a block, first in one repeated layout and then in varying layouts. In the varying-layout tasks, every episode starts from a newly sampled layout. In the repeated-layout task, every episode starts from the same layout.

| Task | Training steps until the training success rate first reached 50% | Training success rate of the saved policy | Evaluation success rate on its own layouts |
| --- | ---: | ---: | ---: |
| [FetchReach, varying layouts](./Notebooks/SAC-HER_Fetch-Reach-Multi-Task-environment-Tensorboard-logging02.ipynb) | 11,400 | 100% | 100% |
| [FetchPush, varying layouts](./Notebooks/SAC-HER_Fetch_Push_Multi-Task_environment_32-MPIs.zip) | 7,905,600 (32 environments) | 93% | 87% |
| [FetchPickAndPlace, repeated layout](./Notebooks/SAC-HER_Fetch-PickAndPlace-Single-Task-environment_Dense.ipynb) | 257,600 | 95% | 100% |
| [FetchPickAndPlace, varying layouts](./Notebooks/SAC-HER_Fetch-PickAndPlace-Multi-Task-environment_GOLD.ipynb) | 985,800 | 43% | 46% |

![Training success rate of the four SAC + HER runs](./docs/figures/learning_curves.png)

*Figure 2. Training success rate of the four runs in the table, ordered by task difficulty. Each point averages the last 100 training episodes, and each panel has its own horizontal scale.*

Figure 2 shows how each rate developed. An environment step is one action of the robot. FetchReach reached 100% after 15,400 steps. FetchPush needed millions of steps. However, it collected experience from 32 environments in parallel and therefore performed one gradient update (one adjustment of the network's weights) for every 32 steps. Measured in gradient updates, it first reached 50% after about 247,000, comparable to the 257,600 steps of the repeated-layout pick-and-place run, which used one environment and therefore performed one update per step ([Supporting analysis](#supporting-analysis-why-did-the-32-environment-pick-and-place-runs-learn-less) explains why updates, not steps, limited the 32-environment runs). The varying-layout pick-and-place run improved slowly, fluctuated between about 35% and 60% after its first million steps, and its recorded output ends at 43%.

![Success rate of each policy on the layouts it was trained on](./docs/figures/in_distribution.png)

*Figure 3. Each saved policy evaluated on the layouts it was trained on: 100 new layouts from the training distribution for the varying-layout tasks, and 100 repetitions of the training layout for the repeated-layout task. Error bars show 95% Wilson confidence intervals, and dashed lines show the no-action baseline.*

A training success rate is recorded while the robot explores, so Figure 3 tests whether it is a fair estimate of what the saved policy does on its own layouts. We ran each evaluation twice: once with deterministic actions (the action that the policy considers best) and once with actions sampled as during training. The simulation is deterministic, so the deterministic policy repeats the same episode on the repeated layout, whereas sampled actions show whether its success depends on one exact sequence of movements. FetchReach succeeded in all 100 layouts and FetchPush in 87 (88 with sampled actions). The repeated-layout pick-and-place policy succeeded in all 100 repetitions with either kind of action, and the varying-layout policy succeeded in 46 (45 with sampled actions). In other words, the training rates are a fair estimate, and they rank the tasks as follows: reaching is solved almost immediately, pushing is solved in most layouts, pick-and-place is solved reliably when the layout does not change, and pick-and-place over varying layouts is solved in fewer than half of them.

Two details qualify this ranking. The saved FetchPush policy is the checkpoint with the highest mean reward during its run, and that run ended at 71%; a second FetchPush run, stored in [R3L-LOGS](./R3L-LOGS/Fetch-Push_Multi-Task_32-MPI.zip), reached 85%, but its policy was not saved. Furthermore, the repeated-layout pick-and-place run received the dense reward, so its fast learning cannot be attributed to the fixed layout alone.

| FetchReach | FetchPush | Pick-and-place, repeated layout | Pick-and-place, varying layouts |
| :---: | :---: | :---: | :---: |
| ![FetchReach policy on two new layouts](./docs/figures/rollout_reach.gif) | ![FetchPush policy on two new layouts](./docs/figures/rollout_push.gif) | ![Repeated-layout policy on its training layout and on a new layout](./docs/figures/rollout_repeated.gif) | ![Varying-layout policy on a new layout with the goal on the table and one with the goal in the air](./docs/figures/rollout_varying.gif) |

*Figure 4. Episodes of the saved policies, chosen by a fixed rule rather than by hand. FetchReach and FetchPush show new layouts 1 and 2. The repeated-layout policy shows its training layout and then new layout 1. The varying-layout policy shows the first new layout with the goal on the table (layout 8) and the first with the goal in the air (layout 1).*

## 3. Does a policy that masters its layouts work on other layouts?

The repeated-layout policy solves its training layout in every repetition, so we next tested how far this competence extends. We ran both pick-and-place policies on the same 100 new layouts and, separately, moved the block or the goal of the repeated layout by a known distance in 16 directions.

![Generalisation of the two pick-and-place policies](./docs/figures/generalisation.png)

*Figure 5. (a) Success of the two pick-and-place policies on the repeated layout (100 episodes with sampled actions) and on the 100 new layouts, split by the height of the goal. (b) Success when the block of the repeated layout is moved, and (c) when its goal is moved sideways or raised, each over 16 directions with deterministic actions. With deterministic actions, the varying-layout policy misses the exact repeated layout, so the training layout appears only in (a).*

The repeated-layout policy succeeded in only 5 of the 100 new layouts, against 3 for an arm that does not move, whereas the varying-layout policy succeeded in 46 (Figure 5a). The policy that mastered its layout therefore did not transfer to new ones, while the policy with the lower training rate did. However, the split by goal height shows what the varying-layout policy learned. FetchPickAndPlace places the goal in the air in about half of its layouts (54 of these 100). The varying-layout policy succeeded in 45 of the 46 layouts with the goal on the table, but in only 1 of the 54 with the goal in the air. We also recorded the height of the block: it rose by more than 2 cm in only 1 of the 100 new layouts. In other words, the varying-layout policy learned to push the block to any goal on the table, but not to lift it, and its 46% is the share of layouts that can be solved without lifting.

Figures 5b and 5c measure the extent of the repeated-layout policy's competence. It succeeded in every direction when the block was moved by up to 5 cm, and in 75% of directions at 12 cm. It also tolerated a goal moved sideways by up to 5 cm, but succeeded in only 19% of directions at 12 cm. Its training goal lies on the table, and when the goal was raised by 5 cm it succeeded in 31% of directions, and at 10 cm or more in none. More specifically, the repeated-layout policy learned to move the block to a goal within about 5 cm of its training layout, but it learned neither the rest of the table nor how to lift the block. The varying-layout policy succeeded in at least 69% of directions for every sideways move of the block or the goal, and it also failed once the goal was raised by 5 cm or more.

The two policies therefore represent the two ends of a trade-off. A policy trained on one layout masters that layout and its neighbourhood within 500,000 steps, but its competence does not extend beyond it; in this sense it overfits to its training layout. A policy trained on varying layouts transfers across the table, but within 2 million steps it learned only the part of the task that the sparse reward reinforced most often, which is pushing. The original HER study ([Andrychowicz et al., 2017](https://arxiv.org/abs/1707.01495)) first trained pick-and-place by starting training episodes from a demonstration state, and later reported that training is possible without it when the goal is sometimes on the table and sometimes in the air, which is the distribution used here. Our run shows that, within 2 million steps, SAC + HER under this distribution had learned only the half of the task that lies on the table. These conclusions rest on a single training run per configuration, and the repeated-layout run received the dense reward, so repeated runs with matched rewards are needed before the size of the trade-off can be stated with confidence.

## 4. Next step: sharing policies between specialised agents with MOSAIC

The results above suggest that neither a single specialised policy nor a single general policy is sufficient. Specialised policies learn quickly but cover only a small neighbourhood of layouts, whereas a general policy covers more layouts but learns slowly and, in our runs, did not learn to lift the block. This raises the question of whether a group of agents, each learning its own layout or task, could reuse what the other agents have already learned, rather than every agent learning from its own sparse reward alone.

MOSAIC (Modular Sharing and Composition in Collective Learning) addresses this question (S. Nath, C. Peridis, et al., *Policy Search, Retrieval, and Composition via Task Similarity in Collaborative Agentic Systems*, AAAI 2026). Each agent shares a frozen network backbone and learns a binary mask over its weights for its own task. Agents describe their tasks by an embedding computed from their recent experience, and an agent requests masks only from peers whose embedding is similar to its own and whose performance is higher. It then combines its own mask with the received masks through learned weights. In the paper, MOSAIC was evaluated with PPO on navigation and partially observable benchmarks, where it learned faster than agents that learn in isolation. The method is in principle independent of the learning algorithm, but it has not yet been tested with an off-policy algorithm, with HER, or on robot manipulation.

We plan to apply MOSAIC to SAC + HER on the Fetch tasks. This requires three changes, each of which we will test separately:

- **Masks for the actor and the critics.** SAC learns an actor and two critics, so each agent needs masks for all three networks, and the composition must keep the critics consistent with the composed actor.
- **Task embeddings from unmodified experience.** HER changes the goal and the reward of replayed episodes, so we plan to compute the embedding from the episodes as they were collected, together with their goals, in order that it describes the task rather than the relabelling.
- **Success instead of reward for selecting peers.** With a sparse reward, most agents report the same reward early in training. We therefore plan to compare peers by their success rate.

The first experiment will train a group of agents, each on one repeated layout, together with agents on FetchReach and FetchPush. It will then compare MOSAIC with the varying-layout policy of Section 3 on the same 100 new layouts, with the same total number of environment steps and several training runs. MOSAIC can only compose skills that some agent has learned. For that reason, the group must include at least one agent whose layouts require lifting, for example trained with the block starting in the gripper, if the composed policy is to place the block in the air. This part of the work is planned, and this repository does not yet contain an implementation of MOSAIC.

## Supporting analysis: why did the 32-environment pick-and-place runs learn less?

Three further runs trained SAC + HER on pick-and-place with varying layouts, but collected experience from 32 environments in parallel. Their success rate never exceeded 21%, although one of them collected 7.3 million environment steps, nearly five times more than the single-environment run recorded (Figure 6a). With the default settings of SB3, SAC performs one gradient update for every step of the vectorised environment (the group of parallel environments), regardless of how many environments it contains. As a result, a run with 32 environments performs one update for every 32 collected steps, whereas the single-environment run performs one update for every step.

![Pick-and-place success rate of one and 32 parallel environments](./docs/figures/parallel_environments.png)

*Figure 6. Training success rate of the single-environment run and the three 32-environment runs on pick-and-place with varying layouts, plotted (a) against environment steps and (b) against gradient updates on a logarithmic scale.*

Figure 6b plots the same curves against gradient updates. Over the updates that all four runs performed, their success rates stay between about 2% and 10%. The single-environment run first reached 20% after about 448,000 updates, whereas the longest 32-environment run ended after about 228,000. In other words, the 32-environment runs were not less effective per update; they ended before they had performed as many updates as the single-environment run needed. The recorded output of each 32-environment run also ends well before the 20 million steps it requested. However, these runs also used a higher learning rate (0.001 instead of 0.0003) and started learning later (after 3,500 steps instead of 100). The comparison is therefore consistent with the number of updates being the limiting factor, but it does not isolate it. A 32-environment run that performs 32 gradient updates per vectorised step would make that distinction. The FetchPush runs are consistent with this reading: they also used 32 environments, and the run stored in R3L-LOGS reached 85% after about 625,000 updates.

# Reproducing the figures

[make_figures.py](./docs/make_figures.py) reads the training logs stored in this repository, reloads the saved SAC + HER policies and PPO checkpoints, and writes the figures and the evaluation results ([evaluation.json](./docs/figures/evaluation.json)) to [docs/figures](./docs/figures). The evaluation uses layout seeds 10,000 to 10,099, and sampled actions use a fixed random seed, so repeated runs produce the same results. Reloading the PPO checkpoints requires Ray 2.6.1, which is included in [Linux-Server-environment.yml](./Linux-Server-environment.yml). The Linux environment files set `MUJOCO_GL=egl`; the command below overrides it with OSMesa, which renders without a display or a GPU:

```bash
conda activate R3L
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python docs/make_figures.py
```

Start with the FetchReach notebook linked in the table of Section 2. It shows how we create the environment, train and save the policy, and reload it to render the arm's movements. The recorded training output can be read without running the notebook. More experiments are in [Notebooks](./Notebooks), and saved logs and checkpoints are in [R3L-LOGS](./R3L-LOGS), [Gymnasium_Pick_Place_0](./Gymnasium_Pick_Place_0), and [SAC+HER_Multi-Task_Fetch-Push_32-MPI](./SAC+HER_Multi-Task_Fetch-Push_32-MPI).

These results come from simulation, and they do not establish whether the learned behaviour transfers to a physical robot.
