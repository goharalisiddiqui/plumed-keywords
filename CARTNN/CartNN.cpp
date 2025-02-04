  /* +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
   Copyright (c) 2011-2018 The plumed team
   (see the PEOPLE file at the root of the distribution for a list of names)

   See http://www.plumed.org for more information.

   This file is part of plumed, version 2.

   plumed is free software: you can redistribute it and/or modify
   it under the terms of the GNU Lesser General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   plumed is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU Lesser General Public License for more details.

   You should have received a copy of the GNU Lesser General Public License
   along with plumed.  If not, see <http://www.gnu.org/licenses/>.
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++ */
#include <function/Function.h>
#include "tools/Communicator.h"
#include <core/Colvar.h>
#include "colvar/ActionRegister.h"

#include <torch/script.h>
#include <torch/torch.h>

#include "stdio.h"
#include <cmath>

using namespace std;
using namespace torch::indexing;

std::vector<float> tensor_to_vector(const torch::Tensor& x) 
{
    return std::vector<float>(x.data<float>(), x.data<float>() + x.numel());
}

namespace PLMD {
namespace colvar {

//+PLUMEDOC FUNCTION PYTORCH MODEL
/*
Load a model trained with Pytorch. The derivatives are set using native backpropagation in Pytorch.

\par Examples
Define a model that takes as inputs two distances d1 and d2 

\plumedfile
model: PYTORCH_MODEL MODEL=model.pt ARG=d1,d2
\endplumedfile

The N nodes of the neural network are saved as "model.node-0", "model.node-1", ..., "model.node-(N-1)".

*/
//+ENDPLUMEDOC


class CartNNModel : public Colvar {
  unsigned _n_in;
  unsigned _n_out;
  torch::jit::script::Module _model;
  torch::Device device = at::kCPU;
  std::vector<AtomNumber> alist;
  
  public:
    explicit CartNNModel(const ActionOptions&);
    void calculate();
    static void registerKeywords(Keywords& keys);
};


PLUMED_REGISTER_ACTION(CartNNModel,"CARTNN")

void CartNNModel::registerKeywords(Keywords& keys) 
{
  Colvar::registerKeywords(keys);
  keys.add("atoms","ATOMS","List of atoms");
  keys.add("optional","MODEL","filename of the trained model");
  keys.addOutputComponent("node", "default", "NN outputs"); 
}


CartNNModel::CartNNModel(const ActionOptions&ao): 
PLUMED_COLVAR_INIT(ao)
{
  //number of inputs of the model
  parseAtomList("ATOMS",alist);
  _n_in=alist.size();

  //parse model name
  std::string fname="model.pt";
  parse("MODEL",fname); 
 
  //deserialize the model from file
  try {
    _model = torch::jit::load(fname);
  }
  catch (const c10::Error& e) {
    error("Cannot find Pytorch serialized model at " + fname + e.msg());    
  }

  checkRead();
  if (torch::cuda::is_available()) 
  {
    log.printf("CUDA is available. Will do model evaluations on GPU.\n");
    device = torch::kCUDA;
  }
  else
    log.printf("CUDA is NOT! available\n");


  _model.to(device);

  //check the dimension of the output
  log.printf("Checking input dimension:\n");
  std::vector<float> input_test (_n_in * 3);
  torch::Tensor single_input = torch::tensor(input_test).view({1,_n_in,3}).to(device);  
  std::vector<torch::jit::IValue> inputs;
  inputs.push_back( single_input );
  torch::Tensor output = _model.forward( inputs ).toTuple()->elements()[0].toTensor().to(torch::kCPU); 
  vector<float> cvs = tensor_to_vector (output);
  _n_out=cvs.size();

  //create components
  for(unsigned j=0; j<_n_out; j++){
    string name_comp = "node-"+std::to_string(j);
    addComponentWithDerivatives( name_comp );
    componentIsNotPeriodic( name_comp );
  }
  requestAtoms(alist);
 
  //print log
  log.printf("NN Model Loaded: %s \n",fname.c_str());
  log.printf("Number of input: %d \n",_n_in); 
  log.printf("Number of outputs: %d \n",_n_out);
}







void CartNNModel::calculate() 
{
  vector<Vector> pos = getPositions();
  torch::Tensor input_S = torch::ones({1,_n_in, 3});
  for(int i=0; i<_n_in; i++)
    for(int j=0; j<3; j++)
      input_S.index_put_({0,i,j}, pos[i][j]);


  //convert to tensor
  input_S = input_S.to(device);
  input_S.set_requires_grad(true);


  std::vector<torch::jit::IValue> inputs;
  inputs.push_back( input_S );
  

  //calculate output
  torch::Tensor output = _model.forward( inputs ).toTuple()->elements()[0].toTensor();
  output = output.to(torch::kCPU);
  //convert to vector
  vector<float> cvs = tensor_to_vector (output);


  Vector der(0.0,0.0,0.0);
  for (unsigned a=0; a<_n_out; a++)
  {
    // Assign values
    string name_comp = "node-"+std::to_string(a);
    Value* val = getPntrToComponent(name_comp);
    val->set(cvs[a]);

    // Assign derivatives
    output[0][a].backward({},true, false);
    torch::Tensor tder = input_S.grad().to(torch::kCPU);
    for (unsigned k=0; k < _n_in; k++) {
      der[0] = tder[0][k][0].item<float>();
      der[1] = tder[0][k][1].item<float>();
      der[2] = tder[0][k][2].item<float>();
      setAtomsDerivatives(getPntrToComponent(name_comp), k, der);
    }
    input_S.grad().zero_(); // Zero the accumulated gradients
  }

  

}

}
}


