#%%
import wandb, random, os;
from datetime import datetime 
from pathlib import Path
wandb_dir = Path(__file__).resolve().parent / "wandb_logs"
wandb_dir.mkdir(parents=True, exist_ok=True)
#%%
epochs = 140; lr = 0.01
now = datetime.now()
formatted_time = now.strftime("%Y_%m_%d_%H_%M")
file_name = os.path.splitext(os.path.basename(__file__))[0]

wandb.init(
    project="Daun-NLP-wandb-test",
    name=file_name,
    dir=wandb_dir,
    config={     # Track hyperparameters and run metadata
        "py_file_name": file_name,
        "architecture": "CNN",
        "dataset": "CIFAR-100",
        "epochs": epochs,
    }
)
offset = random.random() / 5
print(f"lr: {lr}")
for epoch in range(2, epochs):
    acc = 1 - 2** - epoch - random.random() / epoch - offset
    loss = 2** - epoch + random.random() / epoch + offset
    print(f"Epoch {epoch}: loss={loss} acc={acc}")
    wandb.log({"epoch": epoch, "loss": loss, "metric_name": acc}, step=epoch)
    
wandb.finish()