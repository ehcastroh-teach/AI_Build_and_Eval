{
  description = "AI_Build_and_Eval - interpreter and uv only; every Python library lives in pyproject.toml and uv.lock";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            pkgs.python312
            pkgs.uv
            pkgs.git
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export UV_PYTHON="${pkgs.python312}/bin/python3"

            if [ ! -d .venv ]; then
              echo "No .venv found - running uv sync --frozen to create it..."
              uv sync --frozen
            fi

            echo "AI_Build_and_Eval dev shell ready (uv-managed, project-local)."
            echo "Open the course with: uv run python -m jupyterlab orientation.ipynb"
          '';
        };
      });
}
