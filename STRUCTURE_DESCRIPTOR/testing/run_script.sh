#!/bin/bash

####### CLEANING THE ENV #######
deactivate | true
conda deactivate | true
module purge
spack env deavtivate | true
spack unload --all | true

module load spack_x86_64_v3
################################

####### ENVIRONMENT #######
module load /mnt/projects/sne/Gohar/software_deck/plumed/lib/modulefile 

####### RUN #######

rm plumed.log | true
rm TEST_DERIVS | true
rm TEST_VALUES | true

plumed driver --plumed plumed.dat --mf_xtc ${DATA_DIR}/20220907_MULTICOORDINATION_testing/metad.xtc &> run.log
#srun gmx_mpi mdrun -deffnm metad &> run.log
