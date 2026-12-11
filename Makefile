DIST_DIR := dist

.PHONY: wheel stage all clean

clean:
	rm -rf $(DIST_DIR)

wheel: clean
	python3 -m build --wheel

install: wheel
	pip install --force-reinstall $(DIST_DIR)/*.whl

test:
	python3 -m pytest
