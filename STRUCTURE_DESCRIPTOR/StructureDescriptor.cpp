#include "StructureDescriptor.h"
#include "tools/SwitchingFunction.h"
#include "colvar/ActionRegister.h"
#include "tools/NeighborList.h"
#include "tools/Communicator.h"
#include "tools/OpenMP.h"
#include "stdio.h"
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
  keys.add("atoms","GROUPB","Second list of atoms (if empty, N*(N-1)/2 pairs in GROUPA are counted)");
  keys.addOutputComponent("disc", "default", "Coordination Outputs");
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
  for(unsigned j=0; j<ga_list.size(); j++){
    std::string name_comp = "disc-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }
  // Version >= 2.7.3
  if(gb_list.size()>0) {
    if(doneigh)  nl=Tools::make_unique<NeighborList>(ga_list,gb_list,serial,dopair,pbc,getPbc(),comm,nl_cut,nl_st);
    else         nl=Tools::make_unique<NeighborList>(ga_list,gb_list,serial,dopair,pbc,getPbc(),comm);
  } else {
    if(doneigh)  nl=Tools::make_unique<NeighborList>(ga_list,serial,pbc,getPbc(),comm,nl_cut,nl_st);
    else         nl=Tools::make_unique<NeighborList>(ga_list,serial,pbc,getPbc(),comm);
  }



  requestAtoms(nl->getFullAtomList());
  ga_size = ga_list.size();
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

void StructureDescriptor::prepare() {
  if(nl->getStride()>0) {
    if(firsttime || (getStep()%nl->getStride()==0)) {
      requestAtoms(nl->getFullAtomList());
      invalidateList=true;
      firsttime=false;
    } else {
      requestAtoms(nl->getReducedAtomList());
      invalidateList=false;
      if(getExchangeStep()) error("Neighbor lists should be updated on exchange steps - choose a NL_STRIDE which divides the exchange stride!");
    }
    if(getExchangeStep()) firsttime=true;
  }
}

// calculator
void StructureDescriptor::calculate()
{
  std::vector<unsigned> nneigh(ga_size);
  std::vector<std::vector<Vector>> posneigh(ga_size);
  std::vector<unsigned> nl_list;
  Vector pos;


  if (nl->getStride()>0 && invalidateList) {
    nl->update(getPositions());
  }

  for (unsigned a=0; a<ga_size ;a++){
    nl_list = nl->getNeighbors(a);
    nneigh[a] = nl_list.size();
    for (unsigned i=0; i<nneigh[a]; i++){
      posneigh[a].push_back(getPosition(nl_list[i]));
    }
    if(pbc) pbcApply(posneigh[a]);
  }



  // Print for Debug
  std::cout << nl->size() << std::endl;
  std::cout << ga_size << std::endl;
  for (unsigned a=0; a<ga_size ;a++){
    std::cout << nneigh[a] << std::endl;
    for (unsigned i=0; i<nneigh[a]; i++){
      std::cout << posneigh[a][i] << std::endl;
    }
  }
  

  error("Stop!");
}

}
}