#ifndef __PLUMED_colvar_MyCoordination_h
#define __PLUMED_colvar_MyCoordination_h
#include <core/Colvar.h>
#include <memory>

namespace PLMD {

class NeighborList;

namespace colvar {

class MyCoordinationBase : public Colvar {
  bool pbc;
  bool serial;
  std::unique_ptr<NeighborList> nl;
  bool invalidateList;
  bool firsttime;
  unsigned outsize;

public:
  explicit MyCoordinationBase(const ActionOptions&);
  ~MyCoordinationBase();
// active methods:
  void calculate() override;
  void prepare() override;
  virtual double pairing(double distance,double&dfunc,unsigned i,unsigned j)const=0;
  static void registerKeywords( Keywords& keys );
};

}
}
#endif
