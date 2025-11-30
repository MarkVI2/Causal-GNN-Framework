# References

- Vasuki, V., et al. “Affiliation Recommendation Using Auxiliary Networks.”
  ICDM 2010.
- Zeng, J., et al. “Recommending Interest Groups to Social Media Users.”
  KDD 2009.
- Fortunato, S. “Community Detection in Graphs.” Physics Reports, 2010.
- Liben-Nowell, D., & Kleinberg, J. “The Link Prediction Problem for Social
  Networks.” JASIST, 2007.
- Albert, R., Jeong, H., & Barabási, A.-L. “Error and attack tolerance of
  complex networks.” Nature, 2000.
- Hamilton, W., Ying, Z., & Leskovec, J. "Inductive Representation Learning on
  Large Graphs." NeurIPS, 2017. (See Appendix A for Reddit dataset construction
  details.)
- Wang, M., et al. "Deep Graph Library: A Graph-Centric, Highly-Performant
  Package for Graph Neural Networks." arXiv preprint arXiv:1909.01315, 2019.

## Dataset Descriptions

- **Reddit Dataset**:
  - _Description_: The dataset consists of nodes representing Reddit posts from
    50 large subreddits. Edges are drawn between posts if the same user
    commented on both. Node features are constructed from GloVe word embeddings
    of the post content.
  - _Primary Source_: Hamilton et al. (2017), Appendix A.
  - _Implementation Source_: DGL Documentation, `dgl.data.RedditDataset`.

## BibTeX

```bibtex
@inproceedings{chattopadhyay2019neural,
  title={Neural Network Attributions: A Causal Perspective},
  author={Chattopadhyay, Aditya and Manupriya, Piyushi and Sarkar, Anirban and Balasubramanian, Vineeth N},
  booktitle={International Conference on Machine Learning},
  pages={981--990},
  year={2019},
  organization={PMLR}
}

@inproceedings{hamilton2017inductive,
  title={Inductive representation learning on large graphs},
  author={Hamilton, Will and Ying, Zhitao and Leskovec, Jure},
  booktitle={Advances in neural information processing systems},
  volume={30},
  year={2017},
  note={See Appendix A for Reddit dataset construction details.}
}

@article{wang2019deep,
  title={Deep Graph Library: A Graph-Centric, Highly-Performant Package for Graph Neural Networks},
  author={Wang, Minjie and Zheng, Da and Ye, Zihao and Gan, Quan and Li, Mufei and Song, Xiang and Zhou, Jinjing and Ma, Chao and Yu, Lingfan and Gai, Yu and others},
  journal={arXiv preprint arXiv:1909.01315},
  year={2019}
}
```

For BibTeX, see the LaTeX report or request a .bib file.
