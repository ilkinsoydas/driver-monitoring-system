import modal

from src.models.cnn_tcn.modal_train import (
    PROJECT_ROOT, REMOTE_ROOT, base_image, data_volume, output_volume,
)

app = modal.App("driver-monitoring-exp21-optuna")
image = base_image.pip_install("optuna>=4.4,<5").add_local_dir(
    PROJECT_ROOT / "src", remote_path="/project/src"
)


@app.function(image=image, gpu="L4", cpu=8, memory=32768, timeout=86400,
              max_containers=1, volumes={"/project/data": data_volume, "/project/outputs": output_volume})
def search():
    from src.models.cnn_tcn.optuna_search import run

    output_volume.reload()
    run(REMOTE_ROOT, output_volume.commit)
