"""CLI: real commands are wired; reserved commands refuse instead of printing fake results."""

from camir.cli import PLANNED, build_parser, main


def test_help_and_parser():
    assert main([]) == 0
    p = build_parser()
    assert p.parse_args(["smoke", "--mock"]).mock is True


def test_reserved_commands_do_not_fake_results(capsys):
    for cmd in PLANNED:
        assert main([cmd]) == 2
        assert "not implemented yet" in capsys.readouterr().out
