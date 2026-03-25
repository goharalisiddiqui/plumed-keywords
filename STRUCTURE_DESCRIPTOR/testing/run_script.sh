#!/bin/bash

####### CLEANING THE ENV #######
deactivate | true
conda deactivate | true
module purge
spack env deavtivate | true
spack unload --all | true

################################

####### ENVIRONMENT #######
# This part is specific to NanoHPC. Basically you need to load make plumed available
module load spack_x86_64_v3 || echo "No spack module available. You are probably not on NanoHPC, please modify the script to load your plumed module"
module load /mnt/projects/sne/Gohar/software_deck/plumed/lib/modulefile # Load your plumed module

####### RUN #######

rm plumed.log | true
rm TEST_DERIVS | true
rm TEST_VALUES | true
rm bck.* | true

plumed driver --plumed plumed.dat --ixyz test_traj.xyz &> run.log
