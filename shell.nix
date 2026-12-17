let
  pkgs = import <nixpkgs> {};
  py = pkgs.python313.withPackages (ps: with ps; [
    gdown
    numpy
    pillow
    matplotlib
    opencv4
    pandas
    scipy
    torch
    kornia
  ]);
in pkgs.mkShell {
  packages = [ py ];

  # the pycolmap wheel needs libstdc++ and friends at runtime
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
    pkgs.libGL
    pkgs.glib
  ];

  shellHook = ''
  if [ ! -d .venv ] || [ "$(readlink -f .venv/bin/python)" != "$(readlink -f ${py}/bin/python)" ]; then
    rm -rf .venv
    python -m venv --system-site-packages .venv
  fi
  source .venv/bin/activate
  pip install --quiet pycolmap
'';
}
