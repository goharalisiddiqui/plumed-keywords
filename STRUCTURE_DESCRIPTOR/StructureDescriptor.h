#ifndef __PLUMED_colvar_StructureDescriptor_h
#define __PLUMED_colvar_StructureDescriptor_h
#include <core/Colvar.h>
#include <memory>

namespace PLMD {

class NeighborList;

namespace colvar {

class StructureDescriptor : public Colvar {
  bool pbc;
  bool serial;
  std::unique_ptr<NeighborList> nl;
  std::vector<AtomNumber> ga_list;
  std::vector<AtomNumber> gb_list;
  bool invalidateList;
  bool firsttime;
  unsigned ga_size;

public:
  explicit StructureDescriptor(const ActionOptions&);
  ~StructureDescriptor();
// active methods:
  void calculate();
  void prepare();
  static void registerKeywords( Keywords& keys );

  void calculateAngle(const std::vector<Vector>&, double&, std::vector<Vector>&, Tensor&);
};

}
}
#endif
