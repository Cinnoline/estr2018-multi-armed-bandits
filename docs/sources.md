# Consulted sources and claim support

Consulted on 2026-11-13. We paraphrase and derive equations in our own notation; no large passages or publisher figures are reproduced. The downloaded/input publications are not redistributed in this repository.

1. Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, second edition, MIT Press. Chapter 2 from the user's supplied library extract: action values, incremental empirical means, epsilon-greedy, UCB, repeated testbeds. Publisher details checked at https://mitpress.mit.edu/9780262039246/reinforcement-learning/ .
2. Lattimore and Szepesvari (2020), *Bandit Algorithms*, Cambridge University Press. Free online edition https://tor-lattimore.com/downloads/book/book.pdf . Chapters 4 (regret/count decomposition), 5 (concentration), 7 (adaptive sample-size issue and UCB analysis). The book's general subgaussian UCB constants need not equal bounded-reward canonical UCB1 constants.
3. Auer, Cesa-Bianchi, and Fischer (2002), *Machine Learning* 47, 235-256, DOI 10.1023/A:1013689704352. Author-hosted paper https://cesa-bianchi.di.unimi.it/Pubblicazioni/ml-02.pdf . Theorem 1 and proof support the exact UCB1 index and regret upper bound stated in the reports.
4. Bubeck and Cesa-Bianchi (2012), *Foundations and Trends in Machine Learning* 5(1), 1-122, DOI 10.1561/2200000024. https://arxiv.org/abs/1204.5721 , section 2.2: optimism and Chernoff-Hoeffding analysis. Contextual/adversarial material is background, not an experimental claim here.
5. Russo, Van Roy, Kazerouni, Osband, and Wen (2018), *Foundations and Trends in Machine Learning* 11(1), 1-96, DOI 10.1561/2200000070. https://arxiv.org/abs/1707.02038 , beta-Bernoulli model and Algorithm 3.2: posterior sampling and success/failure updates. The arXiv version includes later revisions; the bibliography cites the published 2018 article.

Student-t Monte Carlo intervals and Wilson intervals are standard statistical constructions implemented explicitly in `metrics.py`; their formulas, approximation limits, and testing are documented in the report and tests. No claim of exact small-sample coverage for the t intervals or of a multiple-comparison correction is made.
