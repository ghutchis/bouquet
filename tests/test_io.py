"""Unit tests for bouquet.io module."""

import json
import logging

from bouquet.io import (
    atoms_to_xyz_string,
    create_output_directory,
    create_structure_logger,
    initialize_structure_log,
    save_run_parameters,
    save_structure,
    setup_logging,
)


class TestSetupLogging:
    """Tests for the setup_logging function."""

    def test_creates_log_file(self, tmp_path):
        """Test that setup_logging creates a runtime.log file."""
        setup_logging(tmp_path)
        log_file = tmp_path / "runtime.log"
        assert log_file.exists()

    def test_returns_logger(self, tmp_path):
        """Test that setup_logging returns a logger instance."""
        logger = setup_logging(tmp_path)
        assert isinstance(logger, logging.Logger)
        assert logger.name == "bouquet"

    def test_custom_logger_name(self, tmp_path):
        """Test setup_logging with custom logger name."""
        logger = setup_logging(tmp_path, logger_name="custom_test")
        assert logger.name == "custom_test"

    def test_logger_writes_to_file(self, tmp_path):
        """Test that logger writes messages to file."""
        import logging as log_module

        # Clear any existing handlers to avoid conflicts
        log_module.root.handlers.clear()

        logger = setup_logging(tmp_path, logger_name="test_write_unique")
        logger.info("Test message")

        # Force handlers to flush and close
        for handler in logger.handlers[:]:
            handler.flush()
            handler.close()
            logger.removeHandler(handler)

        log_content = (tmp_path / "runtime.log").read_text()
        assert "Test message" in log_content


class TestCreateOutputDirectory:
    """Tests for the create_output_directory function."""

    def test_creates_directory(self, tmp_path, monkeypatch):
        """Test that output directory is created."""
        monkeypatch.chdir(tmp_path)

        args_dict = {"test": "value"}
        out_dir = create_output_directory("test_mol", 42, "gfn2", args_dict)

        assert out_dir.exists()
        assert out_dir.is_dir()

    def test_directory_name_format(self, tmp_path, monkeypatch):
        """Test that directory name follows expected format."""
        monkeypatch.chdir(tmp_path)

        args_dict = {"test": "value"}
        out_dir = create_output_directory("butane", 123, "gfn2", args_dict)

        # Should contain name-seed-method-hash
        assert "butane" in out_dir.name
        assert "123" in out_dir.name
        assert "gfn2" in out_dir.name

    def test_model_file_method_is_one_path_segment(self, tmp_path, monkeypatch):
        """A "mace:<path-or-url>" method labels the run with the model file's stem."""
        monkeypatch.chdir(tmp_path)

        for method in ("mace:/models/MACE-OFF24_medium.model", "mace:https://x.org/a/b.model"):
            out_dir = create_output_directory("mol", 1, method, {})
            assert out_dir.parent == tmp_path / "solutions"
        assert out_dir.name.startswith("mol-1-mace-b-")
        mace_off = create_output_directory("mol", 1, "mace:/models/MACE-OFF24_medium.model", {})
        assert mace_off.name.startswith("mol-1-mace-MACE-OFF24_medium-")

    def test_hash_changes_with_args(self, tmp_path, monkeypatch):
        """Test that different args produce different hashes."""
        monkeypatch.chdir(tmp_path)

        dir1 = create_output_directory("mol", 1, "gfn2", {"a": 1})
        dir2 = create_output_directory("mol", 1, "gfn2", {"a": 2})

        # Last 6 characters (hash) should differ
        assert dir1.name != dir2.name

    def test_creates_parent_directories(self, tmp_path, monkeypatch):
        """Test that parent 'solutions' directory is created."""
        monkeypatch.chdir(tmp_path)

        args_dict = {"test": "value"}
        create_output_directory("test", 1, "gfn2", args_dict)

        assert (tmp_path / "solutions").exists()


class TestSaveRunParameters:
    """Tests for the save_run_parameters function."""

    def test_saves_json_file(self, tmp_path):
        """Test that parameters are saved as JSON."""
        args_dict = {"smiles": "CCCC", "method": "gfn2", "steps": 32}
        save_run_parameters(tmp_path, args_dict)

        params_file = tmp_path / "run_params.json"
        assert params_file.exists()

    def test_json_content_matches(self, tmp_path):
        """Test that saved JSON matches input dictionary."""
        args_dict = {"smiles": "CCCC", "method": "gfn2", "steps": 32}
        save_run_parameters(tmp_path, args_dict)

        with (tmp_path / "run_params.json").open() as f:
            loaded = json.load(f)

        assert loaded == args_dict


class TestSaveStructure:
    """Tests for the save_structure function."""

    def test_saves_xyz_file(self, tmp_path, simple_atoms):
        """Test that structure is saved as XYZ file."""
        save_structure(tmp_path, simple_atoms, "test.xyz")

        xyz_file = tmp_path / "test.xyz"
        assert xyz_file.exists()

    def test_xyz_content_format(self, tmp_path, simple_atoms):
        """Test that XYZ file has correct format."""
        save_structure(tmp_path, simple_atoms, "test.xyz")

        content = (tmp_path / "test.xyz").read_text()
        lines = content.strip().split("\n")

        # First line should be atom count
        assert lines[0].strip() == "3"
        # Third line onwards should have atom positions
        assert lines[2].startswith("O")

    def test_xyz_with_comment(self, tmp_path, simple_atoms):
        """Test that comment is included in XYZ file."""
        save_structure(tmp_path, simple_atoms, "test.xyz", comment="Test comment")

        content = (tmp_path / "test.xyz").read_text()
        lines = content.split("\n")

        # Second line is the comment
        assert "Test comment" in lines[1]


class TestAtomsToXyzString:
    """Tests for the atoms_to_xyz_string function."""

    def test_returns_string(self, simple_atoms):
        """Test that function returns a string."""
        result = atoms_to_xyz_string(simple_atoms)
        assert isinstance(result, str)

    def test_xyz_format(self, simple_atoms):
        """Test that string is in XYZ format."""
        result = atoms_to_xyz_string(simple_atoms)
        lines = result.strip().split("\n")

        # First line is atom count
        assert lines[0].strip() == "3"
        # Should have atoms
        assert "O" in result
        assert "H" in result

    def test_atom_count_matches(self, ethane_atoms):
        """Test that atom count in XYZ matches atoms object."""
        result = atoms_to_xyz_string(ethane_atoms)
        lines = result.strip().split("\n")

        assert int(lines[0].strip()) == len(ethane_atoms)


class TestInitializeStructureLog:
    """Tests for the initialize_structure_log function."""

    def test_creates_csv_file(self, tmp_path):
        """Test that CSV log file is created."""
        log_path, ens_path = initialize_structure_log(tmp_path)

        assert log_path.exists()
        assert log_path.name == "structures.csv"

    def test_returns_paths(self, tmp_path):
        """Test that function returns correct paths."""
        log_path, ens_path = initialize_structure_log(tmp_path)

        assert log_path == tmp_path / "structures.csv"
        assert ens_path == tmp_path / "ensemble.xyz"

    def test_csv_has_headers(self, tmp_path):
        """Test that CSV file has correct headers."""
        log_path, _ = initialize_structure_log(tmp_path)

        content = log_path.read_text()
        assert "time" in content
        assert "xyz" in content
        assert "energy" in content
        assert "ediff" in content

    def test_rerun_truncates_both_files(self, tmp_path, simple_atoms):
        """A rerun into the same directory starts the CSV and the ensemble XYZ
        afresh, so the two stay aligned row-for-frame."""
        import numpy as np

        for _ in range(2):
            log_path, ens_path = initialize_structure_log(tmp_path)
            add_entry = create_structure_logger(log_path, ens_path, -100.0)
            add_entry(np.array([180.0, 60.0]), simple_atoms, -99.5)

        import csv

        with log_path.open(newline="") as fp:
            n_rows = len(list(csv.DictReader(fp)))
        lines = ens_path.read_text().splitlines()
        n_frames = sum(line.strip() == str(len(simple_atoms)) for line in lines)
        assert n_rows == n_frames == 1


class TestCreateStructureLogger:
    """Tests for the create_structure_logger function."""

    def test_returns_callable(self, tmp_path):
        """Test that function returns a callable."""
        log_path, ens_path = initialize_structure_log(tmp_path)
        add_entry = create_structure_logger(log_path, ens_path, -100.0)

        assert callable(add_entry)

    def test_logs_entry_to_csv(self, tmp_path, simple_atoms):
        """Test that entry is logged to CSV file."""
        import numpy as np

        log_path, ens_path = initialize_structure_log(tmp_path)
        add_entry = create_structure_logger(log_path, ens_path, -100.0)

        coords = np.array([180.0, 60.0])
        add_entry(coords, simple_atoms, -99.5)

        content = log_path.read_text()
        # Should have the energy value
        assert "-99.5" in content
        # Should have energy difference (0.5)
        assert "0.5" in content

    def test_logs_entry_to_ensemble(self, tmp_path, simple_atoms):
        """Test that entry is added to ensemble XYZ file."""
        import numpy as np

        log_path, ens_path = initialize_structure_log(tmp_path)
        add_entry = create_structure_logger(log_path, ens_path, -100.0)

        coords = np.array([180.0])
        add_entry(coords, simple_atoms, -99.0)

        content = ens_path.read_text()
        # Should have atom count
        assert "3" in content
        # Should have energy in comment
        assert "-99.0" in content

    def test_multiple_entries(self, tmp_path, simple_atoms):
        """Test logging multiple entries."""
        import csv

        import numpy as np

        log_path, ens_path = initialize_structure_log(tmp_path)
        add_entry = create_structure_logger(log_path, ens_path, -100.0)

        for i in range(3):
            coords = np.array([180.0 + i * 10])
            add_entry(coords, simple_atoms, -99.0 + i)

        # CSV should have header + 3 entries (use csv reader to handle embedded newlines)
        with log_path.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3  # 3 entries (header is not counted by DictReader)

        # Ensemble should have 3 structures
        ens_content = ens_path.read_text()
        # Count number of structures - first one starts at beginning, rest have \n3\n
        # The pattern is: "3\n" at start + "\n3\n" for subsequent structures
        structure_count = 1 + ens_content.count("\n3\n")  # first structure + rest
        assert structure_count == 3  # 3 structures with 3 atoms each
