#!/bin/bash
#SBATCH -J MetaD  
### number of cores
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gpucloud
#SBATCH --mem=5G
#SBATCH --gpus=1
#SBATCH --export=ALL
#SBATCH --time=500:00:00
#SBATCH -o /home/ge45daw/slurm_logs/slurm-%J.out
#SBATCH -e /home/ge45daw/slurm_logs/slurm-%J.err

####### CLEANING THE ENV #######
#module purge
spack env deactivate
spack unload --all
################################

####### LOADING REQUIRED MODULES #######
##AVX METAD
#module load spack_skylake_avx512
spack env activate enhanced-sampling-skylake_avx512
##X64 METAD
#module load spack_x86-64-2
# spack load /lx4gkaw
#spack load py-torch@1.5.0
########################################

####### SETTING ENV VARIABLE #######
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PLUMED_NUM_THREADS=${SLURM_CPUS_PER_TASK}
####################################

####### RUN #######

srun plumed driver --plumed plumed.dat --mf_xtc ${DATA_DIR}/20220907_MULTICOORDINATION_testing/metad.xtc &> run.log
#srun gmx_mpi mdrun -deffnm metad &> run.log
