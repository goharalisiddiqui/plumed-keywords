#include <colvar/Colvar.h>
#include <function/ActionRegister.h>
#include <tools/Pbc.h>

namespace PLMD {
namespace colvar {

class DistanceVector : public Colvar {
  bool pbc;
  int na;
  int nb;

public:
  static void registerKeywords( Keywords& keys );
  explicit DistanceVector(const ActionOptions&);
// active methods:
  void calculate() override;
};

PLUMED_REGISTER_ACTION(DistanceVector,"DISTANCEVECTOR")

void DistanceVector::registerKeywords( Keywords& keys ) {
  Colvar::registerKeywords( keys );
  keys.add("atoms","GROUPA","Calculate the distances between all the atoms in GROUPA and all "
           "the atoms in GROUPB. This must be used in conjunction with GROUPB.");
  keys.add("atoms","GROUPB","Calculate the distances between all the atoms in GROUPA and all the atoms "
           "in GROUPB. This must be used in conjunction with GROUPA.");  
  
  
  keys.addOutputComponent("elem","default","Individual elements of the distance vector");
}

DistanceVector::DistanceVector(const ActionOptions&ao):
  PLUMED_COLVAR_INIT(ao),
  pbc(true)
{
  std::vector<AtomNumber> atomsa,atomsb;

  parseAtomList("GROUPA",atomsa);
  parseAtomList("GROUPB",atomsb);
  this->na = atomsa.size();
  this->nb = atomsb.size();
  if(this->na <= 0 || this->nb <= 0)
    error("Number of specified atoms should be greater than 0");


  bool nopbc=!pbc;
  parseFlag("NOPBC",nopbc);
  pbc=!nopbc;
  checkRead();

  if(pbc) log.printf("  using periodic boundary conditions\n");
  else    log.printf("  without periodic boundary conditions\n");

  //create components
  for(int j=0; j<na*nb; j++){
    std::string name_comp = "elem-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }
  
  std::vector<AtomNumber> allatoms;
  allatoms.insert(allatoms.end(), atomsa.begin(), atomsa.end());
  allatoms.insert(allatoms.end(), atomsb.begin(), atomsb.end());
  requestAtoms(allatoms);
}


// calculator
void DistanceVector::calculate() {

  if(pbc) makeWhole();
  Vector distance;
  double value;
  double invvalue;

  int k = 0;
  for (int i=0; i < na; i++)
  {
    for (int j = na; j < na + nb; j++)
    {
      distance = delta(getPosition(i),getPosition(j));
      value=distance.modulo();
      invvalue=1.0/value;

      std::string name_comp = "elem-"+std::to_string(k);
      Value* val = getPntrToComponent(name_comp);
      val->set(value);
      setAtomsDerivatives(val, 0, -invvalue*distance);
      setAtomsDerivatives(val, 1, invvalue*distance);
      setBoxDerivativesNoPbc(val);
      k++;
    }
  }


}

}
}



