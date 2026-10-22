"""Arm c12_hierchain_cap: c12_hierchain + the caption as level -1 of the chain.

hier.caption_link=True: each annotated box gets one extra link before link 0,
child = caption T, parent = box text, s_hat = 1, eta = eta_hi, always valid, same
1/(4 n_ann) prefactor as links 0-3 (see losses.hier_chain_terms)."""
from .c12_hierchain import dataset, hier, model, optim, train

hier.caption_link = True
