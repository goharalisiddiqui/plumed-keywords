#ifndef __PLUMED_colvar_MultiCoordination_h
#define __PLUMED_colvar_MultiCoordination_h
#include <core/Colvar.h>
#include <memory>

namespace PLMD {

class NeighborList;

namespace colvar {

class MultiCoordinationBase : public Colvar {
  bool pbc;
  bool serial;
  std::unique_ptr<NeighborList> nl;
  std::vector<AtomNumber> ga_lista;
  bool invalidateList;
  bool firsttime;
  unsigned outsize;

public:
  explicit MultiCoordinationBase(const ActionOptions&);
  ~MultiCoordinationBase();
// active methods:
  void calculate() override;
  void prepare() override;
  virtual double pairing(double distance,double&dfunc,unsigned i,unsigned j)const=0;
  static void registerKeywords( Keywords& keys );
};

}
}
#endif
