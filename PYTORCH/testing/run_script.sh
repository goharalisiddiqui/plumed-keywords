#!/bin/bash
#SBATCH -J Plumed-Pytorch 
### number of cores
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -n 8
#SBATCH -p gpucloud
#SBATCH --mem=10G
##SBATCH --gpus=1
##SBATCH --hint=compute_bound
#SBATCH --export=ALL
#SBATCH --time=500:00:00
#SBATCH -o /home/ge45daw/slurm_logs/slurm-%J.out
#SBATCH -e /home/ge45daw/slurm_logs/slurm-%J.err

####### CLEANING THE ENV #######
module purge
spack env deactivate
spack unload --all
################################

####### LOADING REQUIRED MODULES #######
##AVX METAD
module load spack_skylake_avx512
spack env activate enhanced_sampling-skylake_avx512
##X64 METAD
# module load spack_x86-64-2
# spack env activate enhanced_sampling-haswell
########################################

####### SETTING ENV VARIABLE #######
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PLUMED_NUM_THREADS=${SLURM_CPUS_PER_TASK}
####################################

####### RUN #######

srun --cpu-bind verbose plumed driver --plumed plumed.dat --mf_xtc ${DATA_DIR}/20220907_MULTICOORDINATION_testing/metad.xtc &> run.log
grep -E 'PLUMED: [0-9][A-Z] [0-9]+ s ' run.log >> bm.txt
#srun gmx_mpi mdrun -deffnm metad &> run.log
