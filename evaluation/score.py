"""WP09's scorer and independent recomputation, unchanged, on results outside the submodule. Prints no score.

  python -B -m evaluation.score RESULTS_FOLDER score-inner|score-test|recompute
"""
import contextlib
import io
import sys

from evaluation.baseline import connect


def main(out, what):
    wp09 = connect(out)
    if what == "recompute":
        with contextlib.redirect_stdout(io.StringIO()):
            wp09.recompute.main()  # exits with 1 if anything disagrees or is missing
    else:
        wp09.score.score(what.removeprefix("score-"), allow_incomplete=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
