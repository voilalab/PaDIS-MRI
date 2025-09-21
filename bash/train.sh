CUDA_VISIBLE_DEVICES=9
NPROC=1
LOADER=Numpy
ANATOMY=brain
DATA=noisy
SNR=32dB
ROOT=/home/rohan/EDM-FastMRI
ROOT_DATA=/data/rohan/brain_train_d384_s500
BATCH_SIZE=8
NORMALIZE=0
PRECOND=edm
AUGMENT=0

torchrun --standalone --nproc_per_node=$NPROC train.py \
 --outdir=$ROOT/models/edm/$ANATOMY/$SNR \
 --data=$ROOT_DATA/$SNR \
 --cond=0 --arch=ddpmpp --duration=10 \
 --batch=$BATCH_SIZE --cbase=128 --cres=1,1,2,2,2,2,2 \
 --lr=5e-5 --ema=0.5 --dropout=0.05 \
 --desc=container_test --tick=1 --snap=50 \
 --dump=200 --seed=2025 --precond=$PRECOND --augment=$AUGMENT \
 --normalize=$NORMALIZE --loader=$LOADER --gpu=$CUDA_VISIBLE_DEVICES 



# EDM Fast MRI (200) Run
#  CUDA_VISIBLE_DEVICES=6
# NPROC=1
# LOADER=Numpy
# ANATOMY=brain
# DATA=noisy
# SNR=32dB
# ROOT=/home/rohan/EDM-FastMRI
# ROOT_DATA=/data/datasets/fastmri/brain_train_d384_s200
# BATCH_SIZE=4
# NORMALIZE=0
# PRECOND=edm
# AUGMENT=0

# torchrun --standalone --nproc_per_node=$NPROC train.py \
#  --outdir=$ROOT/models/edm/$ANATOMY/$SNR \
#  --data=$ROOT_DATA/$SNR \
#  --cond=0 --arch=ddpmpp --duration=10 \
#  --batch=$BATCH_SIZE --cbase=128 --cres=1,1,2,2,2,2,2 \
#  --lr=1e-4 --ema=0.5 --dropout=0.05 \
#  --desc=container_test --tick=1 --snap=10 \
#  --dump=200 --seed=2023 --precond=$PRECOND --augment=$AUGMENT \
#  --normalize=$NORMALIZE --loader=$LOADER --gpu=$CUDA_VISIBLE_DEVICES