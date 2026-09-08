import os
import torch
import wandb
from monai.config import print_config
from monai.networks.nets import UNETR

from transforms import *
from plot_age_distribution import *
from load_data import *
from loss import *
from train import *
from testfunction import *
from testfunction import test


print_config()
# Set the PYTORCH_CUDA_ALLOC_CONF to avoid memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Set up Weights & Biases
if wandb.run is None:
    wandb.init(project="unetr_brain_ageISBIFT", settings=wandb.Settings(start_method="fork", _service_wait=300))
    wandb.run.name = 'x'

# Set CUDA launch blocking to help with debugging
torch.backends.cudnn.benchmark = True
#CUDA_LAUNCH_BLOCKING = 1
os.environ['TORCH_USE_CUDA_DSA'] = '1'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    """
    Main function to initialize the model, load data, and run training and testing phases.

    Returns:
        None
    """
    # Specify the name of the directory to save models and logs
    #directory_name = "unetr_brain_age"
    directory_name = "unetr_brain_ageISBIFT"
    # Create the directory
    os.makedirs(directory_name, exist_ok=True)

    # Initialize the UNet model for 3D input of size (128, 160, 128)
    model = UNETR(
        spatial_dims=3,  # 3D input for dimensions (128, 160, 128)
        in_channels=2,   # Number of input channels
        out_channels=1,  # Number of output channels
        img_size=(128, 128, 128),  # Input image size
        # feature_size=48,  # Feature size, adjust based on your needs
        # hidden_size=768,  # Hidden size of the transformer
        # mlp_dim=3072,     # MLP dimension in the transformer
        # num_heads=12,     # Number of attention heads
        # pos_embed="perceptron",  # Position embedding method
        # norm_name="instance",  # Normalization type
        # dropout_rate=0.0,  # Dropout rate
    )


    # Use DataParallel if multiple GPUs are available
    model = torch.nn.DataParallel(model).to(device)

    # Initialize optimizer and scheduler
    lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=70, gamma=0.6)
    max_epochs = 1000

    # Load the last model weights (if available)
    model, optimizer, scheduler, start_epoch, last_val_loss, best_val_loss = load_last_model(model, optimizer, scheduler, directory_name)

   # Call the load_data function to create datasets and dataloaders
    ds_train, train_loader, ds_val, val_loader, ds_test, test_loader = load_data(directory_name, "/work/souza_lab/tasneem/CNS_SKULLSTRIPPEDFT/matched_files_CNS.csv")

    # Start training
    train(train_loader, val_loader, model, optimizer, scheduler, max_epochs, directory_name, start_epoch=start_epoch)

    # Test the trained model
    test_csv_path = os.path.join(directory_name, "test_set.csv")
    test(test_loader, model, directory_name, test_csv_path)

if __name__ == "__main__":
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Using CPU.")
    
    main()
