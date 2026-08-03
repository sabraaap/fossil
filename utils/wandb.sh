# Activate conda environment
# --------------------------

source ~/.bashrc

VENV_NAME=myenv
conda activate myenv

create_wandb_sweep () {
    SWEEP_NAME=$1
    SWEEP_CONFIG=$2
    wandb sweep --name "$SWEEP_NAME" "$SWEEP_CONFIG" >wandb_tmp.txt 2>&1
    # cat wandb_tmp.txt | echo # Only uncomment me if you suspect an error and need to see it. Leaving me uncommented will break things.
    SWEEP_ID=$(awk '/wandb agent/{ match($0, /wandb agent (.+)/, arr); print arr[1]; }' wandb_tmp.txt)
    rm wandb_tmp.txt
    echo $SWEEP_ID
}
