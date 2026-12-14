![](Bilevel.jpg)

## Description

Official repository for "Near-Optimal Nonconvex-Strongly-Convex Bilevel Optimization with Fully First-Order Oracles" and a series of follow-up works. In these works, we give comprehensive studies on the computability of the problem, lower complexity bounds, and near-optimal deterministic/stochastic algorithms. See the code for [1,2] in the `LLM` folder, and the code for [3,4] in the `medium_sized` folder.

## News

* (2026/11) Our lower bound paper [4] was accepted by JMLR 2026.

* (2026/11) [Zhang et al.](https://arxiv.org/abs/2610.03633) showed the tight stochastic lower bound of $\Omega(\kappa^{11} \epsilon^{-6})$, indicating that our stochastic method [1] is optimal up to logarithmic factors.
 
* (2026/10) [Gu, Wu, & Yang](https://arxiv.org/abs/2609.21905) improved our stochastic lower bound in [4] to $\Omega(\kappa^8 \epsilon^{-6})$, showing our stochastic method [1] is tight in $\epsilon$. In the follow-up [Pan and Yang](https://arxiv.org/abs/2610.01843), they also showed that our stochastic method for highly smooth problems is also tight in $\epsilon$.

* (2026/8) Merge [4] with [Ji, ICML 2026](https://arxiv.org/abs/2511.19656) and add many improvements made by GPT 5.5 Pro.

* (2026/1) F2SA-p [3] for near-optimal stochastic highly smooth problems was accepted by ICLR 2026.

* (2025/11) We posted a paper [4] about lower bounds on arXiv.

* (2025/5) F2BA was accepted by JMLR 2025. We also changed our codebase to [ScaleBiO](https://github.com/2003pro/ScaleBiO) in the JMLR revision.

* (2024/5) Our work on hardness results [2] was accepted by COLT 2024, and we also extended the analysis of F2BA to structured nonconvex-nonconvex (NC-NC) problems.

* (2023/6) We proved F2BA [1] is near-optimal for nonconvex-strongly-convex (NC-SC) problems and posted our result on arXiv.

## Reference 

* [1] **Lesi Chen**, Yaohua Ma, and Jingzhao Zhang, _Near-Optimal Nonconvex-Strongly-Convex Bilevel Optimization with Fully First-Order Oracles_ [[JMLR 2025]](https://arxiv.org/abs/2306.14853)
* [2] **Lesi Chen**, Jing Xu, and Jingzhao Zhang, _On Finding Small Hyper-Gradients in Bilevel Optimization: Hardness Results and Improved Analysis_ [[COLT 2024]](https://arxiv.org/abs/2301.00712)
* [3] **Lesi Chen**, Junru Li, El Mahdi Chayti, and Jingzhao Zhang, _Faster Gradient Methods for Highly-smooth Stochastic Bilevel Optimization_ [[ICLR 2026]](https://arxiv.org/abs/2509.02937)
* [4] **Lesi Chen**, Kaiyi Ji, and Jingzhao Zhang. _On the Condition Number Dependency in Bilevel Optimization_ [[JMLR 2026]](https://arxiv.org/abs/2511.22331)
