{
  description = "Implementation of numerical solvers used in the Machines in Motion Laboratory";

  inputs.gepetto.url = "github:gepetto/nix";

  outputs =
    inputs:
    inputs.gepetto.lib.mkFlakoboros inputs (
      { lib, ... }:
      let
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./benchmarks
            ./bindings
            ./examples
            ./include
            ./python
            ./src
            ./tests
            ./CMakeLists.txt
            ./package.xml
          ];
        };
      in
      {
        # extraDevPyPackages = [ "mim-solvers" ];
        extraPyPackages = [ "pytest" ];
        extraPackages = [ "colcon" ];
        overrideAttrs.mim-solvers = {
          patches = [ ];
          inherit src;
        };
        pyOverrideAttrs.mim-solvers = {
          patches = [ ];
          inherit src;
        };
      }
    );
}
