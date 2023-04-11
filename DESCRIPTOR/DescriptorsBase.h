#ifndef __PLUMED_colvar_DescriptorsBase_h
#define __PLUMED_colvar_DescriptorsBase_h
#include "Colvar.h"
#include <memory>

namespace PLMD {

class NeighborList;

namespace colvar {

class DescriptorsBase : public Colvar {
  bool pbc;
  bool serial;
  std::unique_ptr<NeighborList> nl;
  bool invalidateList;
  bool firsttime;

public:
  explicit DescriptorsBase(const ActionOptions&);
  ~DescriptorsBase();
// active methods:
  void calculate() override;
  void prepare() override;
  virtual double pairing(double distance,double&dfunc,unsigned i,unsigned j)const=0;
  static void registerKeywords( Keywords& keys );
};

}
}
#endif
