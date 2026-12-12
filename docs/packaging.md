# Packaging demuvo for Debian and Ubuntu

This guide explains how demuvo becomes a `.deb` file, so you can read the files and
build it yourself. The files are in `packaging/`.

## What a .deb is

A `.deb` is an archive with two parts: the files to put on the disk (under `/usr/...`)
and a control file that says what the package is called and what it needs. `apt`
reads the control file, installs what is missing, and then unpacks the files.

You can look inside one without installing it:

```bash
dpkg-deb -I dist-deb/demuvo_0.1.0_all.deb    # the control file
dpkg-deb -c dist-deb/demuvo_0.1.0_all.deb    # the list of files
```

## Two packages

| Package | Holds | Why |
| --- | --- | --- |
| `demuvo` | the program, a launcher entry, icons, a man page, docs and examples | the app |
| `python3-robomath` | the robomath library | demuvo needs it, and `apt` cannot get a package from PyPI |

robomath stays a PyPI library: `pip install robomath` is still its main route. Its
`.deb` exists so that `apt install demuvo` can find everything.

## The files of a package

Each package has a `debian/` folder. These are the files in
`packaging/demuvo/debian/`, in the order to read them.

| File | What it does |
| --- | --- |
| `control` | The name, the build needs (`Build-Depends`), the run needs (`Depends`, `Recommends`, `Suggests`) and the description. |
| `rules` | A Makefile. `dh` runs the standard steps; two small lines change what this project needs. |
| `changelog` | The version, with a fixed layout. `dpkg-buildpackage` reads the version from here. |
| `copyright` | The licence of each file, in a layout tools can read. |
| `source/format` | `3.0 (native)` - the source is the project itself, with no separate upstream tarball. |
| `demuvo.install` | Files to copy into the package, with the folder each goes to. |
| `demuvo.docs`, `demuvo.examples`, `demuvo.manpages` | The same, for docs, examples and the man page. |
| `demuvo.desktop` | The launcher entry, which the system menu reads. |
| `demuvo.1` | The man page, in roff. |

Three words in `control` are worth knowing:

- **Depends** - `apt` installs these, or refuses to install the package.
- **Recommends** - `apt` installs these unless told not to. demuvo recommends
  `libglfw3` and `libgl1`, which only the window needs.
- **Suggests** - `apt` only mentions these. demuvo suggests a compiler for plug-ins
  in C++ or Rust.

`${python3:Depends}` is not a fixed text. The tool `dh_python3` fills it in at build
time from `pyproject.toml`, so `numpy`, `fonttools` and `robomath` become
`python3-numpy`, `python3-fonttools` and `python3-robomath`. It only runs when
`rules` says `--with python3`. The first build left that out, so the package had no
`Depends` at all; `lintian` caught it.

## Build

```bash
packaging/build-deb.sh
```

It needs Docker. It starts a clean Debian 13 container, so nothing on your machine
changes the result. The script:

1. Copies the committed files of each project and adds its `debian/` folder.
2. Installs the build needs with `mk-build-deps`, which reads `Build-Depends`.
3. Runs `dpkg-buildpackage`, which runs `debian/rules`. Under it, `pybuild` builds a
   wheel, `dh_auto_install` unpacks it into `debian/<package>/`, `dh_python3` writes
   the dependencies, and `dpkg-deb` packs the folder.
4. Runs `lintian`, which checks the `.deb` against Debian's rules.

The packages and the log (`build.log`) land in `dist-deb/`. Read the log: every step
has a line there.

To see the step-by-step form on a Debian machine, run `dpkg-buildpackage -us -uc -b`
in a folder that holds the project and its `debian/` folder.

## Test

```bash
packaging/test-deb.sh
```

It installs both files in a clean Debian 13 container and a clean Ubuntu 24.04
container, then runs the version, a check, a seed run, the determinism check, a
trace, a benchmark, a C++ plug-in and the window on a virtual screen.

Ubuntu 24.04 has Python 3.12 and an older numpy than Debian 13. The package was built
on Debian 13 and installs there too, because it is plain Python and says so
(`Architecture: all`).

## What lintian still says

- `duplicate-font-file` - demuvo ships Roboto, and Debian has the same font in
  `fonts-roboto-*`. demuvo reads the system's copy first. Dropping the copy and
  depending on the font package is the Debian way; it is not done yet.
- `image-file-in-usr-lib` (pedantic) - the icons for the window sit with the code,
  where the program reads them.

## Native means no upstream tarball

A package in the Debian archive has an original tarball of the project and a patch
set on top, in format `3.0 (quilt)`. This one is `3.0 (native)`: simpler, and fine
for a package that you build and publish yourself. The archive would ask for the
other format.

## Next steps

- **A PPA** - a Launchpad repository, so people run `sudo add-apt-repository` and
  then `apt install demuvo`. It builds from a signed source package, which `build-deb.sh`
  does not make yet (`dpkg-buildpackage -S` does).
- **The Debian archive** - needs the `quilt` format, a sponsor and a release of every
  dependency in Debian. robomath would need to go in first.
- **Other formats** - Flatpak and AppImage bundle everything, so one file works on
  most Linux systems.
