from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from Cython.Build import cythonize

class BuildExtAutoFlags(build_ext):
    def build_extensions(self):
        if self.compiler.compiler_type == "msvc":
            compile_args = ["/O2", "/openmp"]
            link_args = []
        else:
            compile_args = ["-O3", "-fopenmp"]
            link_args = ["-fopenmp"]
        for ext in self.extensions:
            ext.extra_compile_args = compile_args
            ext.extra_link_args = link_args
        super().build_extensions()
extensions = [Extension("impl_cython", ["impl_cython.pyx"])]
setup(
    name="impl_cython",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
    cmdclass={"build_ext": BuildExtAutoFlags},
)