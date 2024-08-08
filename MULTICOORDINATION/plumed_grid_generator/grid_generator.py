import sys
import argparse, os
import numpy as np
import pandas as pd
import time

def read_pdb(pdb_path):
    colspecs = [(0, 6), (17,20), (30, 38), (38, 46), (46, 54), (76, 78)]

    names = ['IDF', 'residue', 'x', 'y', 'z', 'elem']


    pdb = pd.read_fwf(pdb_path, names=names, colspecs=colspecs)
    pdb.drop(pdb[pdb.IDF != 'ATOM'].index, inplace=True)
    pdb.drop(pdb[pdb.elem == 'H'].index, inplace=True)
    # pdb.drop(pdb[[a not in ["DA", "DT", "DG", "DC"] for a in pdb.residue]].index, inplace=True) # ckit
    # pdb.drop(pdb[[a not in ["ACE", "ALA", "NME"] for a in pdb.residue]].index, inplace=True) # ala2
    # pdb.drop(pdb[[a not in ["TYR", "ASP", "PRO", "GLU", "THR", "GLY", "TRP"] for a in pdb.residue]].index, inplace=True) # chignolin
    # print(pdb.residue)
    pdb = pdb.astype({'x':'float','y':'float','z':'float'})
    return pdb


"""parsing arguments"""
def parse_args():
    desc = "Plumed input file generator for solvation descriptors"
    parser = argparse.ArgumentParser(description=desc)

    parser.add_argument('--centerx', type=float, help='X-coordinate of the center of the descriptors grid.')
    parser.add_argument('--centery', type=float, help='Y-coordinate of the center of the descriptors grid.')
    parser.add_argument('--centerz', type=float, help='Z-coordinate of the center of the descriptors grid.')

    parser.add_argument('--diax', type=float, help='Size in the X-direction of the descriptors grid.')
    parser.add_argument('--diay', type=float, help='Size in the Y-direction of the descriptors grid.')
    parser.add_argument('--diaz', type=float, help='Size in the Z-direction of the descriptors grid.')

    parser.add_argument('--pdb', type=str, help='PDB file to get the grid from')
    parser.add_argument('--xfrac', default=1.5, type=float, help='fraction of the molecule in x direction that grid should cover')
    parser.add_argument('--yfrac', default=1.5, type=float, help='fraction of the molecule in y direction that grid should cover')
    parser.add_argument('--zfrac', default=1.5, type=float, help='fraction of the molecule in z direction that grid should cover')

    parser.add_argument('--nx', type=int, help='Number pf points in the X-direction of the descriptors grid.', required=True)
    parser.add_argument('--ny', type=int, help='Number pf points in the Y-direction of the descriptors grid.', required=True)
    parser.add_argument('--nz', type=int, help='Number pf points in the Z-direction of the descriptors grid.', required=True)

    parser.add_argument('--outfile', default='./out.dat',type=str, help='Output file for plumed', required=True)
    return parser.parse_args()

def check_args(args):
    pdbprovided = False
    if None in [args.centerx, args.centery, args.centerz, args.diax, args.diay, args.diaz]:
        if args.pdb is None:
            raise ValueError("Either center and span or a pdb file must be provideid")
        else:
            pdbprovided, coordprovided = True, False
    else:
        if args.pdb is None:
            pdbprovided, coordprovided = False, True
        else:
            pdbprovided, coordprovided = True, True
    return pdbprovided, coordprovided

def save_ppdb(pdb_path, points):
    os.popen(f"cp {pdb_path} ./grid_visualizer.pdb")
    os.popen("truncate -s -4 grid_visualizer.pdb")
    time.sleep(1)
    colspecs = [(0, 6),(6, 11), (21, 22), (22,26)]
    names = ['IDF','n_atom','chain','n_residue']
    pdb = pd.read_fwf(pdb_path, names=names, colspecs=colspecs)
    pdb.drop(pdb[pdb.IDF != 'ATOM'].index, inplace=True)
    pdb = pdb.astype({'n_atom':'int','chain':'str','n_residue':'int'})
    next_n_atoms = pdb["n_atom"].max() + 1
    next_n_residue = pdb["n_residue"].max() + 1
    with open("./grid_visualizer.pdb", "a+") as pfile:
        pfile.write("\n")
        for i,point in enumerate(points):
            pfile.write("ATOM  %5d   C1 RAG C%4d    %8.3f%8.3f%8.3f  1.00  1.00           C\n" % (next_n_atoms + i,next_n_residue,point[0] * 10.0, point[1]*10.0, point[2]*10.0))
        pfile.write("END")



def main():
    args = parse_args()
    pdb_available, coordprovided = check_args(args)
    if pdb_available:
        pdb = read_pdb(args.pdb)
    if not coordprovided:
        centerx = pdb["x"].mean() * 0.1
        centery = pdb["y"].mean() * 0.1
        centerz = pdb["z"].mean() * 0.1

        diax = (pdb["x"].max() - pdb["x"].min()) * 0.1 * args.xfrac
        diay = (pdb["y"].max() - pdb["y"].min()) * 0.1 * args.yfrac
        diaz = (pdb["z"].max() - pdb["z"].min()) * 0.1 * args.zfrac
    else:
        centerx = args.centerx
        centery = args.centery
        centerz = args.centerz

        diax = args.diax
        diay = args.diay
        diaz = args.diaz

        print("COORDINATES PROVIDED:")
        print("diax=%.2f" % (diax))
        print("diay=%.2f" % (diay))
        print("diay=%.2f" % (diay))
        print("centerx=%.2f" % (centerx))
        print("centery=%.2f" % (centery))
        print("centerz=%.2f" % (centerz))

    xstart = centerx - (diax*0.5)
    xend = centerx + (diax*0.5)
    gx = np.linspace(xstart, xend, args.nx)

    ystart = centery - (diay*0.5)
    yend = centery + (diay*0.5)
    gy = np.linspace(ystart, yend, args.ny)

    zstart = centerz - (diaz*0.5)
    zend = centerz + (diaz*0.5)
    gz = np.linspace(zstart, zend, args.nz)

    grid = np.meshgrid(gx, gy, gz)

    perms = np.array(grid).T.reshape(-1,3)
    perms = perms[perms[:,2].argsort()]
    perms = perms[perms[:,1].argsort(kind='mergesort')]
    perms = perms[perms[:,0].argsort(kind='mergesort')]


    if pdb_available and True:
        save_ppdb(args.pdb, perms)
    n = perms.shape[0]
    x_spacing = diax/args.nx
    y_spacing = diay/args.ny
    z_spacing = diaz/args.nz

    print(f"Total number of Points={n}")
    print("X-spacing=%.2f" % (x_spacing))
    print("Y-spacing=%.2f" % (y_spacing))
    print("Z-spacing=%.2f" % (z_spacing))
    print(f"\nSaved to file {args.outfile}")
    # r_o = np.sqrt(x_spacing**2 + y_spacing**2 + z_spacing**2)
    r_o = min([x_spacing, y_spacing, z_spacing]) * 0.25
    with open(args.outfile, 'w') as of:
        for ind,point in enumerate(perms):
            of.write("v%d: FIXEDATOM AT=%.2f,%.2f,%.2f\n" % (ind, point[0],point[1],point[2]))

        of.write("\n\n")
        of.write("sol_desc: GROUP ATOMS=%s\n" % ",".join([f"v{a}" for a in range(n)]))
        of.write(f"solvec: MULTICOORDINATION GROUPA=sol_desc GROUPB=WO SWITCH={{RATIONAL D_0=0.0 R_0={r_o:.2f} NN=2 MM=6}} NLIST NL_CUTOFF={2.0 * r_o:.2f} NL_STRIDE=5")
        # of.write(f"solvec: MULTICOORDINATION GROUPA=sol_desc GROUPB=WO SWITCH={{RATIONAL D_0=0.0 R_0=0.25 NN=2 MM=6}} NLIST NL_CUTOFF=1.0 NL_STRIDE=5")
        of.write("\n\n")

        # Decided to deactivate this since it does not make a difference as I normalize the input of autoencoder anyway
        # for i in range(n):
        #     of.write("s%d: MATHEVAL ARG=VV.disc-%d FUNC=(x/2.5)-1.0 PERIODIC=NO\n" % (i,i))


    # print(perms)





if __name__ == '__main__':
    main()

