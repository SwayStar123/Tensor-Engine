# moe_ec: refused

The frontend (36fae2e31) refuses expert-choice routing in every form tried: the reference gather / index_add dispatch
(`model.py`, `engine/freeze.log`: `getitem_10: top-k dispatch from topk: an index into a region tensor that is not a
flat slot index, token or member`), top-k over the token axis, the paper's one-hot dispatch, a dense masked form, and
dense threshold forms via sort or argsort. Its only routed form is token choice (top-k over each token's experts),
which drops the case's distinguishing feature, so there is no faithful concession and no frozen table. Repros and
verbatim errors: `author_notes.md`, logs in `engine/`.
