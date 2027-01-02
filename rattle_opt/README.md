# Symmetric wavelet tree split

Both models compute two output bands using an ordered, unfused binary64 recurrence with symmetric reflection. The optimized model skips reflection checks in the interior. The preconditions in each kernel bound the input length and require valid filters and buffers. Native compilers may contract operations and round differently.

AI agents wrote these separate x86-64 Linux Rattle models and proofs. The proofs do not cover the native patch or the linked shared library.

Use x86-64 Linux with AVX2 and Bazel 9.3.1. Put [Rattlecage](https://github.com/offlineartisan/rattlecage/tree/3225c5de77a8f5fb70d40fee70f8457b60d583ff) in a sibling directory named `rattlecage`. Follow its [toolchain instructions](https://github.com/offlineartisan/rattlecage/blob/3225c5de77a8f5fb70d40fee70f8457b60d583ff/README.md#building-the-toolchain). The build checks the proofs. The tests exercise examples.

```sh
cd rattle_opt
bazel build //base:tree_base //opt:tree_opt
bazel test //base:tree_base_test //opt:tree_opt_test
```
