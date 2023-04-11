#include <colvar/Colvar.h>
#include <function/ActionRegister.h>
#include <tools/Pbc.h>

namespace PLMD {
namespace colvar {

class StructVector : public Colvar {
  bool pbc;
  int na;
  int nb;

public:
  static void registerKeywords( Keywords& keys );
  explicit StructVector(const ActionOptions&);
// active methods:
  void calculate() override;
};

PLUMED_REGISTER_ACTION(StructVector,"STRUCTVECTOR")

void StructVector::registerKeywords( Keywords& keys ) {
  Colvar::registerKeywords( keys );
  keys.add("atoms","ATOMS","Calculate a vector of all the distances of the given atoms");
  
  
  keys.addOutputComponent("elem","default","Individual elements of the distance vector");
}

StructVector::StructVector(const ActionOptions&ao):
  PLUMED_COLVAR_INIT(ao),
  pbc(true)
{
  std::vector<AtomNumber> atomsa,atomsb;

  parseAtomList("ATOMS",atomsa);
  this->na = atomsa.size();
  if(this->na <= 0)
    error("Number of specified atoms should be greater than 0");


  bool nopbc=!pbc;
  parseFlag("NOPBC",nopbc);
  pbc=!nopbc;
  checkRead();

  if(pbc) log.printf("  using periodic boundary conditions\n");
  else    log.printf("  without periodic boundary conditions\n");

  int n_out = (na*na - na)/2;
  //create components
  for(int j=0; j<n_out; j++){
    std::string name_comp = "elem-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }
   
  std::vector<AtomNumber> allatoms;
  allatoms.insert(allatoms.end(), atomsa.begin(), atomsa.end());
  requestAtoms(allatoms);
}


// calculator
void StructVector::calculate() {

  if(pbc) makeWhole();
  Vector distance;
  double value;
  double invvalue;

  int k = 0;
  for (int i=0; i < na; i++)
  {
    for (int j = i + 1; j < na; j++)
    {
      distance = delta(getPosition(i),getPosition(j));
      value=distance.modulo();
      invvalue=1.0/value;

      std::string name_comp = "elem-"+std::to_string(k);
      Value* val = getPntrToComponent(name_comp);
      setAtomsDerivatives(val, i, -invvalue*distance);
      setAtomsDerivatives(val, j, invvalue*distance);
      setBoxDerivativesNoPbc(val);
      val->set(value);
      k++;
    }
  }


}

}
}



