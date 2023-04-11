#!/bin/bash
#SBATCH -J MetaD  
### number of cores
#SBATCH -c 1
#SBATCH -n 8
#SBATCH -N 1
#SBATCH -p gpucloud
# #SBATCH -B 2:8:2
#SBATCH --mem=60G
#SBATCH --gpus=1
#SBATCH --time=500:00:00
#SBATCH --export=ALL
#SBATCH -o /home/ge45daw/slurm_logs/slurm-%J.out
#SBATCH -e /home/ge45daw/slurm_logs/slurm-%J.err

####### CLEANING THE ENV #######
module purge
spack env deavtivate
spack unload --all
################################

####### LOADING REQUIRED MODULES #######
if [ "$SLURM_JOB_PARTITION" == "gpucloud" ] ; then
    ## GPUCLOUD
    module load spack_skylake_avx512
    spack env activate md_skylake_avx512
elif [ "$SLURM_JOB_PARTITION" == "carlos" ] ; then
    ## CARLOS
    module load spack_x86-64-2
    spack env activate enhanced-sampling_carlos
elif [ "$SLURM_JOB_PARTITION" == "zencloud" ] ; then
    ## ZENCLOUD
    module load spack_x86-64-2
    spack env activate md_zencloud
fi
########################################

####### SETTING ENV VARIABLE #######
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PLUMED_NUM_THREADS=${SLURM_CPUS_PER_TASK}
####################################

####### RUN #######

srun plumed driver --plumed plumed.dat --mf_xtc ${DATA_DIR}/20220907_MULTICOORDINATION_testing/metad.xtc &> run.log
#srun gmx_mpi mdrun -deffnm metad &> run.log
