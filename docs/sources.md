# Sources and provenance

Dataset documentation consulted on 15 November 2026:

- ZOZO's [data release](https://research.zozo.com/data.html) defines `item_id`, `click`, positions 1/2/3, campaign/policy filenames, and `propensity_score`.
- The authors' [OBD README](https://github.com/st-tech/zr-obp/blob/master/obd/README.md) distinguishes small repository example files from full data. We use the user-provided `data/all.csv`.
- Yuta Saito, Shunsuke Aihara, Megumi Matsutani, Yusuke Narita. *Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation*. [arXiv:2008.07146](https://arxiv.org/abs/2008.07146), linked by the release documentation. No valid replay evaluation is claimed here.

The local CSV has no explicit campaign/policy field. Its origin as random/all is the user's declaration, corroborated by constant 0.0125 propensities and the exact selected-count matches. This cannot independently prove file provenance. Checksums are saved in the generated environment metadata; the original selection notebook remains unchanged.

Probability references retained from the earlier consulted project:

1. Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition, MIT Press, 2018, Chapter 2. [Publisher](https://mitpress.mit.edu/9780262039246/reinforcement-learning/).
2. Tor Lattimore and Csaba Szepesvari. *Bandit Algorithms*, Cambridge University Press, 2020, Chapters 4,5,7. [Free edition](https://tor-lattimore.com/downloads/book/book.pdf). Regret, concentration, and adaptive sample counts.
3. Peter Auer, Nicolo Cesa-Bianchi, Paul Fischer. Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning* 47:235-256, 2002. [DOI](https://doi.org/10.1023/A:1013689704352), Theorem 1.
4. Sebastien Bubeck and Nicolo Cesa-Bianchi. Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems. *Foundations and Trends in Machine Learning* 5(1):1-122, 2012. [Open version](https://arxiv.org/abs/1204.5721), section 2.2.
5. Daniel J. Russo, Benjamin Van Roy, Abbas Kazerouni, Ian Osband, Zheng Wen. A Tutorial on Thompson Sampling. *Foundations and Trends in Machine Learning* 11(1):1-96, 2018. [Open version](https://arxiv.org/abs/1707.02038). Beta-Bernoulli updating and posterior draws.

Explicit Wilson score and Student-t Monte Carlo formulas are in `statistics.py`; their different statistical meanings and approximation limitations are in [mathematics.md](mathematics.md). Source figures or old synthetic numerical findings are not reused as current evidence.
