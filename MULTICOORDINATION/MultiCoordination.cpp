#include "MultiCoordination.h"
#include "tools/SwitchingFunction.h"
#include "colvar/ActionRegister.h"
#include "tools/NeighborList.h"
#include "tools/Communicator.h"
#include "tools/OpenMP.h"
#include "stdio.h"


namespace PLMD {
namespace colvar {

void MultiCoordinationBase::registerKeywords( Keywords& keys ) {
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

MultiCoordinationBase::MultiCoordinationBase(const ActionOptions&ao):
  PLUMED_COLVAR_INIT(ao),
  pbc(true),
  serial(false),
  invalidateList(true),
  firsttime(true)
{

  parseFlag("SERIAL",serial);

  std::vector<AtomNumber> gb_lista;
  parseAtomList("GROUPA",ga_lista);
  parseAtomList("GROUPB",gb_lista);

  bool nopbc=!pbc;
  parseFlag("NOPBC",nopbc);
  pbc=!nopbc;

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
  for(unsigned j=0; j<ga_lista.size(); j++){
    std::string name_comp = "disc-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }
  // Version >= 2.7.3
  if(gb_lista.size()>0) {
    if(doneigh)  nl=Tools::make_unique<NeighborList>(ga_lista,gb_lista,serial,dopair,pbc,getPbc(),comm,nl_cut,nl_st);
    else         nl=Tools::make_unique<NeighborList>(ga_lista,gb_lista,serial,dopair,pbc,getPbc(),comm);
  } else {
    if(doneigh)  nl=Tools::make_unique<NeighborList>(ga_lista,serial,pbc,getPbc(),comm,nl_cut,nl_st);
    else         nl=Tools::make_unique<NeighborList>(ga_lista,serial,pbc,getPbc(),comm);
  }



  requestAtoms(nl->getFullAtomList());
  outsize = ga_lista.size();
  // log.printf("Outsize in constructor=  %d\n", outsize);
  log.printf("  between two groups of %u and %u atoms\n",static_cast<unsigned>(ga_lista.size()),static_cast<unsigned>(gb_lista.size()));
  log.printf("  first group:\n");
  for(unsigned int i=0; i<ga_lista.size(); ++i) {
    if ( (i+1) % 25 == 0 ) log.printf("  \n");
    log.printf("  %d", ga_lista[i].serial());
  }
  log.printf("  \n  second group:\n");
  for(unsigned int i=0; i<gb_lista.size(); ++i) {
    if ( (i+1) % 25 == 0 ) log.printf("  \n");
    log.printf("  %d", gb_lista[i].serial());
  }
  log.printf("  \n");
  if(pbc) log.printf("  using periodic boundary conditions\n");
  else    log.printf("  without periodic boundary conditions\n");
  if(dopair) log.printf("  with PAIR option\n");
  if(doneigh) {
    log.printf("  using neighbor lists with\n");
    log.printf("  update every %d steps and cutoff %f\n",nl_st,nl_cut);
  }

//   for(unsigned j=0; j<ga_lista.size(); j++){
//     log.printf("AtomNumer %d is in GROUPA\n", ga_lista[j].serial());
//   }

}

MultiCoordinationBase::~MultiCoordinationBase() {
// destructor required to delete forward declared class
}

void MultiCoordinationBase::prepare() {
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
void MultiCoordinationBase::calculate()
{

  std::vector<double> ncoord(outsize, 0.0);
  std::vector<Tensor> virial(outsize);
  std::vector<std::vector<Vector>> deriv(outsize, std::vector<Vector>(getNumberOfAtoms()));









  if(nl->getStride()>0 && invalidateList) {
    nl->update(getPositions());
  }


  unsigned stride;
  unsigned rank;

  if(serial) {
    stride=1;
    rank=0;
    // log.printf("MultiCoordination not using MPI\n");
  } else {
    stride=comm.Get_size();
    rank=comm.Get_rank();
    // log.printf("MultiCoordination using %d MPI ranks. This is %d rank\n", stride, rank);
  }

  unsigned nt=OpenMP::getNumThreads();
  const unsigned nn=nl->size();
  if(nt*stride*10>nn) nt=1;

  // log.printf("MultiCoordination using %d OpenMP threads\n", nt);
  // log.printf("outsize is %d and getNumberOfAtoms() is %d\n", outsize, getNumberOfAtoms());

  #pragma omp parallel num_threads(nt)
  {
    unsigned int noa = getNumberOfAtoms();
    std::vector<double> omp_ncoord(outsize, 0.0);
    std::vector<Tensor> omp_virial(outsize);
    std::vector<std::vector<Vector>> omp_deriv(outsize, std::vector<Vector>(noa));


    #pragma omp for nowait
    for(unsigned int i=rank; i<nn; i+=stride) {

      Vector distance;
      unsigned i0=nl->getClosePair(i).first;
      unsigned i1=nl->getClosePair(i).second;
      // log.printf("i0 is %d and i1 is %d\n", i0, i1);
      if(getAbsoluteIndex(i0)==getAbsoluteIndex(i1)) continue;

      if(pbc) {
        distance=pbcDistance(getPosition(i0),getPosition(i1));
      } else {
        distance=delta(getPosition(i0),getPosition(i1));
      }

      double dfunc=0.;

    //   unsigned i0a = nl->getFullAtomList()[i0].serial();
    //   unsigned i1a = nl->getFullAtomList()[i1].serial();

      unsigned i0a = getAbsoluteIndex(i0).serial();
      unsigned i1a = getAbsoluteIndex(i1).serial();


      unsigned j;
      unsigned output_ind;
      for (j=0; j<ga_lista.size(); j++){
        if (i0a == ga_lista[j].serial() || i1a == ga_lista[j].serial()){
          output_ind = j;
          break;
        }
      }
    //   log.printf("COORD: ga_lista size is %d. gb_lista size is %d.\n", ga_lista.size());
      if (j == ga_lista.size()){
        log.printf("MULTICOORDIANTION: WARNING! Both atoms %d and %d in neighbour pair not in GROUPA from %d to %d\n", i0a, i1a, ga_lista[0].serial(), ga_lista[ga_lista.size()-1].serial());
        // log.printf("MULTICOORDIANTION: Here is GROUPA;\n");
        // for(unsigned j=0; j<ga_lista.size(); j++){
        //     log.printf("%d, ", ga_lista[j].serial());
        // }
        // log.printf("\nMULTICOORDIANTION: End of GROUPA;\n");
        // log.printf("Absolute indices are i0 = %d and i1 = %d.\n", getAbsoluteIndex(i0), getAbsoluteIndex(i1));
        // error("MULTICOORDIANTION: Halt");
        continue;
      }

      // log.printf("i0 is . i1 is .\n"); // Somehow lead to segfault!!!
      // log.printf("i0 is %d. i1 is %d. i0a is %d. abs(i0) is %d. abs(i1) is %d.\n", i0, i1, i0a,  getAbsoluteIndex(i0),  getAbsoluteIndex(i1));

    //   log.printf("COORD: i0 is %d. i1 is %d. i0a is %d. abs(i0) is %d. abs(i1) is %d.\n", i0, i1, i0a,  getAbsoluteIndex(i0),  getAbsoluteIndex(i1));
    //   log.printf("COORD: noa is %d. outsize is %d.\n", noa, outsize);
    //   log.printf("COORD: fullatomlist size is %d.\n", nl->getFullAtomList().size());

    //   log.printf("COORD: i0 is FullAtomList AtomNumber %d. i1 is FullAtomList AtomNumber %d.\n", nl->getFullAtomList()[i0].serial(), nl->getFullAtomList()[i1].serial());
    //   log.printf("COORD: i0 is ReducedAtomList AtomNumber %d. i1 is ReducedAtomList AtomNumber %d.\n", nl->getReducedAtomList()[i0].serial(), nl->getReducedAtomList()[i1].serial());

      omp_ncoord[output_ind] += pairing(distance.modulo2(), dfunc, i0, i1);

      Vector dd(dfunc*distance);
      Tensor vv(dd,distance);

      omp_deriv[output_ind][i0] -= dd;
      omp_deriv[output_ind][i1] += dd;
      omp_virial[output_ind] -= vv;
    }
    #pragma omp critical
    {
      for (unsigned a=0; a<outsize ;a++){
          for(unsigned i=0; i<getPositions().size(); i++)
          deriv[a][i] += omp_deriv[a][i];
          virial[a] += omp_virial[a];
          ncoord[a] += omp_ncoord[a];
      }
    }
  }

  if(!serial) {
    for (unsigned a=0; a<outsize;a++){
      comm.Sum(ncoord[a]);
      // log.printf("size = %d\n", deriv[a].size());
      if(!deriv[a].empty())
        comm.Sum(&deriv[a][0][0],3*deriv[a].size());
      comm.Sum(virial[a]);
    }
  }

  for (unsigned a=0; a<outsize; a++){
    std::string name_comp = "disc-"+std::to_string(a);
    Value* val = getPntrToComponent(name_comp);
    val->set(ncoord[a]);
    for(unsigned i=0; i<deriv[a].size(); ++i)
      setAtomsDerivatives(val, i, deriv[a][i]);
    setBoxDerivatives(val, virial[a]);
  }
}










class MultiCoordination : public MultiCoordinationBase {
  SwitchingFunction switchingFunction;

public:
  explicit MultiCoordination(const ActionOptions&);
// active methods:
  static void registerKeywords( Keywords& keys );
  double pairing(double distance,double&dfunc,unsigned i,unsigned j)const override;
};

PLUMED_REGISTER_ACTION(MultiCoordination,"MULTICOORDINATION")

void MultiCoordination::registerKeywords( Keywords& keys ) {
  MultiCoordinationBase::registerKeywords(keys);
  keys.add("compulsory","NN","6","The n parameter of the switching function ");
  keys.add("compulsory","MM","0","The m parameter of the switching function; 0 implies 2*NN");
  keys.add("compulsory","D_0","0.0","The d_0 parameter of the switching function");
  keys.add("compulsory","R_0","The r_0 parameter of the switching function");
  keys.add("optional","SWITCH","This keyword is used if you want to employ an alternative to the continuous switching function defined above. "
           "The following provides information on the \\ref switchingfunction that are available. "
           "When this keyword is present you no longer need the NN, MM, D_0 and R_0 keywords.");
}

MultiCoordination::MultiCoordination(const ActionOptions&ao):
  Action(ao),
  MultiCoordinationBase(ao)
{

  std::string sw,errors;
  parse("SWITCH",sw);
  if(sw.length()>0) {
    switchingFunction.set(sw,errors);
    if( errors.length()!=0 ) error("problem reading SWITCH keyword : " + errors );
  } else {
    int nn=6;
    int mm=0;
    double d0=0.0;
    double r0=0.0;
    parse("R_0",r0);
    if(r0<=0.0) error("R_0 should be explicitly specified and positive");
    parse("D_0",d0);
    parse("NN",nn);
    parse("MM",mm);
    switchingFunction.set(nn,mm,r0,d0);
  }

  checkRead();

  log<<"  contacts are counted with cutoff "<<switchingFunction.description()<<"\n";
}

double MultiCoordination::pairing(double distance,double&dfunc,unsigned i,unsigned j)const {
  (void) i; // avoid warnings
  (void) j; // avoid warnings
  return switchingFunction.calculateSqr(distance,dfunc);
}

}

}
