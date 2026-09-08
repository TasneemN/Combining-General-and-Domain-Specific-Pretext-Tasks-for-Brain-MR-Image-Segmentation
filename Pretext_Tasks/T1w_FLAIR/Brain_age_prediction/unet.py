import os
import torch
import wandb
from monai.config import print_config
from monai.networks.nets import UNet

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


# Set CUDA launch blocking to help with debugging
torch.backends.cudnn.benchmark = True
#CUDA_LAUNCH_BLOCKING = 1
os.environ['TORCH_USE_CUDA_DSA'] = '1'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set up Weights & Biases
if wandb.run is None:
    
    #wandb.init(project="unet5", settings=wandb.Settings(start_method="fork", _service_wait=800))
    #wandb.init(project="unet5", settings=wandb.Settings(start_method="thread", _service_wait=300))
    wandb.init(project="unet_brain_ageISBIFT", settings=wandb.Settings(start_method="fork", _service_wait=800))



    wandb.run.name = 'x'


def main():
    """
    Main function to initialize the model, load data, and run training and testing phases.

    Returns:
        None
    """
    # Specify the name of the directory to save models and logs
    #directory_name = "unet_brain_age1"
    #directory_name = "unet_brain_ageISBI2"
    directory_name = "unet_brain_ageISBIFT"
    # Create the directory
    os.makedirs(directory_name, exist_ok=True)

    # Initialize your model, optimizer, scheduler, etc.


    # Initialize the UNet model for 3D input of size (128, 160, 128)
    model = UNet(
        spatial_dims=3,  # 3D input for dimensions (128, 160, 128)
        in_channels=2,   # Number of input channels
        out_channels=1,  # Number of output channels
        channels=(16, 32, 64, 128, 256),  # Channel sizes; adjust these as needed
        strides=(2, 2, 2, 2),  # Strides for downsampling
        num_res_units=2,  # Number of residual units per layer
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


