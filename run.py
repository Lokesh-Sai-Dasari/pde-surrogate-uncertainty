"""Run the experiment.

    python run.py --smoke            # tiny end-to-end check on the CPU
    python run.py --full --out out   # the real experiment (GPU recommended)

See `python run.py --help` for the options.
"""

if __name__ == "__main__":
    # Imported here, not at the top, so the data-generation worker processes
    # (which re-read this file when they start) do not load torch.
    from darcy_uq.pipeline import main
    main()
