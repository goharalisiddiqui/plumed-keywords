#include "StructureDescriptor.h"
#include "colvar/ActionRegister.h"
#include "tools/NeighborList.h"
#include "tools/Communicator.h"
#include "tools/OpenMP.h"
#include "stdio.h"
#include "tools/Angle.h"
#include <iostream>


namespace PLMD {
namespace colvar {

PLUMED_REGISTER_ACTION(StructureDescriptor,"STRUCTURE_DESCRIPTOR")

void StructureDescriptor::registerKeywords( Keywords& keys ) {
  Colvar::registerKeywords(keys);
  keys.addFlag("SERIAL",false,"Perform the calculation in serial - for debug purpose");
  keys.addFlag("PAIR",false,"Pair only 1st element of the 1st group with 1st element in the second, etc");
  keys.addFlag("NLIST",false,"Use a neighbor list to speed up the calculation");
  keys.add("optional","NL_CUTOFF","The cutoff for the neighbor list");
  keys.add("optional","NL_STRIDE","The frequency with which we are updating the atoms in the neighbor list");
  keys.add("atoms","GROUPA","First list of atoms");
  keys.add("atoms","GROUPB","Second list of atoms");
  keys.addOutputComponent("nneigh", "default", "Number of neighbors");
  keys.addOutputComponent("posneigh", "default", "Displacement vectors to 6 nearest neighbors");
  keys.addOutputComponent("angneigh", "default", "Displacement vectors to 6 nearest neighbors");
}

StructureDescriptor::StructureDescriptor(const ActionOptions&ao):
  PLUMED_COLVAR_INIT(ao),
  pbc(true),
  serial(false),
  invalidateList(true),
  firsttime(true)
{

  parseFlag("SERIAL",serial);

  
  parseAtomList("GROUPA", ga_list);
  parseAtomList("GROUPB", gb_list);

  bool nopbc=false;
  parseFlag("NOPBC",nopbc);
  pbc = !nopbc;

// pair stuff
  bool dopair=false;
  parseFlag("PAIR",dopair);

// neighbor list stuff
  bool doneigh=false;
  double nl_cut=0.0;
  int nl_st=0;
  parseFlag("NLIST",doneigh);
  if(doneigh) {
    parse("NL_CUTOFF",nl_cut);
    if(nl_cut<=0.0) error("NL_CUTOFF should be explicitly specified and positive");
    parse("NL_STRIDE",nl_st);
    if(nl_st<=0) error("NL_STRIDE should be explicitly specified and positive");
  }

  //create components

  // Number of neighbors
  for(unsigned j=0; j<ga_list.size(); j++){
    std::string name_comp = "nneigh-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }

  // Displacement vectors to 6 nearest neighbors
  // for(unsigned j=0; j<ga_list.size(); j++){
  //   for(unsigned i=0; i<6; i++){
  //     std::string name_comp_X = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"x";
  //     addComponentWithDerivatives( name_comp_X );
  //     componentIsNotPeriodic( name_comp_X );
  //     std::string name_comp_Y = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"y";
  //     addComponentWithDerivatives( name_comp_Y );
  //     componentIsNotPeriodic( name_comp_Y );
  //     std::string name_comp_Z = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"z";
  //     addComponentWithDerivatives( name_comp_Z );
  //     componentIsNotPeriodic( name_comp_Z );
  //   }
  // }

  // All angle of every Pb to 6 nearest neighbors (total 15 angles)
  for(unsigned j=0; j<ga_list.size(); j++){
    for(unsigned i=0; i<15; i++){
      std::string name_comp_X = "angneigh-"+std::to_string(j)+"-"+std::to_string(i);
      addComponentWithDerivatives( name_comp_X );
      componentIsNotPeriodic( name_comp_X );
    }
  }

  // Compatible with PLUMED Version >= 2.7.3
  if(doneigh)  nl=Tools::make_unique<NeighborList>(ga_list,gb_list,serial,dopair,pbc,getPbc(),comm,nl_cut,nl_st);
  else         nl=Tools::make_unique<NeighborList>(ga_list,gb_list,serial,dopair,pbc,getPbc(),comm);

  requestAtoms(nl->getFullAtomList()); // Ask PLUEMD to give us the full list of atoms in the neighbor list

  ga_size = ga_list.size();


  // Logging
  log.printf("  between two groups of %u and %u atoms\n",static_cast<unsigned>(ga_list.size()),static_cast<unsigned>(gb_list.size()));
  log.printf("  first group:\n");
  for(unsigned int i=0; i<ga_list.size(); ++i) {
    if ( (i+1) % 25 == 0 ) log.printf("  \n");
    log.printf("  %d", ga_list[i].serial());
  }
  log.printf("  \n  second group:\n");
  for(unsigned int i=0; i<gb_list.size(); ++i) {
    if ( (i+1) % 25 == 0 ) log.printf("  \n");
    log.printf("  %d", gb_list[i].serial());
  }
  log.printf("  \n");
  if(pbc) log.printf("  using periodic boundary conditions\n");
  else    log.printf("  without periodic boundary conditions\n");
  if(dopair) log.printf("  with PAIR option\n");
  if(doneigh) {
    log.printf("  using neighbor lists with\n");
    log.printf("  update every %d steps and cutoff %f\n",nl_st,nl_cut);
  }


}

StructureDescriptor::~StructureDescriptor() {
// destructor required to delete forward declared class
}

// called before calculate(), here we update the atoms we get from PLUMED in the calculate() function, we get all the atoms if we need to update the NL or only the atoms in the NL if we do not need to update it.
void StructureDescriptor::prepare() { 
  if(nl->getStride()>0) { // Only update if we are using a neighbor list
    if(firsttime || (getStep()%nl->getStride()==0)) { // For the first step or every NL update stride, we get the full list of atoms so that the NL can be updated in calculate()
      requestAtoms(nl->getFullAtomList());
      invalidateList=true; // We need to update the neighbor list in calculate()
      firsttime=false;
    } else {
      requestAtoms(nl->getReducedAtomList()); // We only need the atoms that are in the neighbor list if we do not update it
      invalidateList=false; // Do not update the neighbor list in calculate()
      if(getExchangeStep()) error("Neighbor lists should be updated on exchange steps - choose a NL_STRIDE which divides the exchange stride!"); // Used in replica exchange method
    }
    if(getExchangeStep()) firsttime=true; // We need to update the neighbor list in the next step if this is the exchange step of the replica exchange method
  }
}

// calculator
void StructureDescriptor::calculate()
{
  std::vector<unsigned> nneigh(ga_size);
  std::vector<Vector> pos(ga_size);
  std::vector<std::vector<Vector>> posneigh(ga_size);
  std::vector<unsigned> nl_list;
  Vector vec_temp;

  if (nl->getStride()>0 && invalidateList) {
    nl->update(getPositions());
  }

  // We save the number of neighbors and the position of the neighbors
  for (unsigned a=0; a<ga_size ;a++){
    nl_list = nl->getNeighbors(a);
    nneigh[a] = nl->getNeighbors(a).size();
    pos[a] = getPosition(a);
    for (unsigned i=0; i<nneigh[a]; i++){
      vec_temp = delta(pos[a],getPosition(nl_list[i]));
      posneigh[a].push_back(vec_temp);
    }
    if(pbc) pbcApply(posneigh[a]);
  }


  // We set the number of neighbors
  for(unsigned j=0; j<ga_size; j++){
    std::string name_comp = "nneigh-"+std::to_string(j);
    Value* val = getPntrToComponent(name_comp);
    val->set(nneigh[j]);
  }


  /////////////////////////////////////////////// DEBUG

  // for (unsigned a=0; a<ga_size ;a++){
  //   log.printf("Size:  %d\n", posneigh[a].size());
  //   nl_list = nl->getNeighbors(a);
  //   log.printf("Pos:  %d %f %f %f\n", a, pos[a][0], pos[a][1], pos[a][2]);
  //   for (unsigned i=0; i<nneigh[a]; i++){
  //     log.printf("Pos_neigh:  %d %f %f %f\n", nl_list[i], posneigh[a][i][0], posneigh[a][i][1], posneigh[a][i][2]);
  //   }
  //   pbcApply(posneigh[a]);
  //   log.printf("After PbcApply \n");
  //   for (unsigned i=0; i<nneigh[a]; i++){
  //     log.printf("Pos:  %d %f %f %f\n", nl_list[i], posneigh[a][i][0], posneigh[a][i][1], posneigh[a][i][2]);
  //   }
  // }
  // error("Stop!");

  /////////////////////////////////////////////// END DEBUG

  // Calculate the angle
  double value;
  std::vector<Vector> derivs(3, Vector());
  Tensor virial;
  unsigned l, num_n;

  for (unsigned i=0; i<ga_size ;i++){
    l = 0;
    num_n = 6;
    nl_list = nl->getNeighbors(i);
    for (unsigned j=0; j<num_n; j++){
      for (unsigned k=j+1; k<num_n; k++) {
        if (j >= nneigh[i] || k >= nneigh[i]) { // If number of neighbors is less than 6, we set the value to 0.0
          value = 0.0;
          std::string name_comp = "angneigh-"+std::to_string(i)+"-"+std::to_string(l++);
          Value* val = getPntrToComponent(name_comp);
          val->set(value);
          setAtomsDerivatives(val, i, derivs[0]); 
          for (unsigned m=0; m<getNumberOfAtoms(); m++) {
            if (m == i) continue;
            setAtomsDerivatives(val, m, Vector(0.0, 0.0, 0.0));
          }
          setBoxDerivativesNoPbc(val);
        }
        else {
          std::vector<Vector> pos2 = {posneigh[i][j], posneigh[i][k]};
          calculateAngle(pos2, value, derivs, virial);
          std::string name_comp = "angneigh-"+std::to_string(i)+"-"+std::to_string(l++);
          Value* val = getPntrToComponent(name_comp);
          val->set(value);
          setAtomsDerivatives(val, i, derivs[0]); // derivative of the angle with respect to the center atom
          setAtomsDerivatives(val, nl_list[j], derivs[1]); // derivative of the angle with respect to the first neighbor in angle
          setAtomsDerivatives(val, nl_list[k], derivs[2]); // derivative of the angle with respect to the second neighbor in angle
          for (unsigned m=0; m<getNumberOfAtoms(); m++) {
            if (m == i || m == nl_list[j] || m == nl_list[k]) continue;
            setAtomsDerivatives(val, m, Vector(0.0, 0.0, 0.0)); // for all other atoms, the derivative of this angle is 0.0
          }
          setBoxDerivativesNoPbc(val); // This automatically sets the virial if all the atomic derivatives are set correctly
        }
      }
    }
  }




  // for(unsigned i=0; i<derivs[0].size(); ++i) {
  //   setAtomsDerivatives( i, derivs[0][i] );
  // }
  // setBoxDerivatives( virial[0] );

  // Set the components

  

  // Displacement vectors to 6 nearest neighbors
  // for(unsigned j=0; j<ga_size; j++){
  //   for(unsigned i=0; i<6; i++){
  //     std::string name_comp_X = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"x";
  //     Value* val_X = getPntrToComponent(name_comp_X);
  //     if (nneigh[j] > i){
  //       val_X->set(posneigh[j][i][0] - pos[j][0]);
  //     } else {
  //       val_X->set(0.0);
  //     }

  //     std::string name_comp_Y = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"y";
  //     Value* val_Y = getPntrToComponent(name_comp_Y);
  //     if (nneigh[j] > i){
  //       val_Y->set(posneigh[j][i][1] - pos[j][1]);
  //     } else {
  //       val_Y->set(0.0);
  //     }

  //     std::string name_comp_Z = "posneigh-"+std::to_string(j)+"-"+std::to_string(i)+"z";
  //     Value* val_Z = getPntrToComponent(name_comp_Z);
  //     if (nneigh[j] > i){
  //       val_Z->set(posneigh[j][i][2] - pos[j][2]);
  //     } else {
  //       val_Z->set(0.0);
  //     }
  //   }
  // }

}

void StructureDescriptor::calculateAngle(const std::vector<Vector>& pos, 
  double& vals, std::vector<Vector>& derivs, Tensor& virial) {

    Vector dij,dik;
    Vector ddij,ddik;
    PLMD::Angle a;

    dij=pos[0];
    dik=pos[1];

    vals = a.compute(dij,dik,ddij,ddik);

    derivs[0]=ddik+ddij;
    derivs[1]=-ddik;
    derivs[2]=-ddij;
}

}
}