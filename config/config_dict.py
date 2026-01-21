cfg = dict(
    epochs=9000,
    bs=8,
    is_val=True,
    lr=0.00005,
    lr_start=5e-3,
    n_cats=2,
    MIN_AREA_THRESHOLD=100,
    DBSCAN_EPS=0.5,
    DBSCAN_MIN_SAMPLES=50,
    weight_decay=5e-4,
    warmup_iters=1000,
    max_iter=150000,
    iter=5,
    input_channel=128,
    fea_stride=8,
    alpha=2.0,
    conv_stride=9

)
