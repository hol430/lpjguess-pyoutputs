"""Single-choice rows for comparing sites and outputs in the Shiny explorers."""

from collections.abc import Callable
from itertools import count

from shiny import Inputs, Outputs, Session, module, reactive, render, ui

from ._explorer import output_choices
from .observations import ObservationRegistry


_STYLE = """
.lpjguess-picker .shiny-input-container {
    flex: 1;
    min-width: 0;
    margin-bottom: 0;
}
.lpjguess-picker .control-label { position: absolute; margin: 0; }
.lpjguess-picker .selectize-control { margin-bottom: 0; }
.lpjguess-picker .selectize-input .item {
    max-width: calc(100% - 3px);
    white-space: normal;
    overflow-wrap: anywhere;
}
.lpjguess-picker .btn.lpjguess-remove {
    width: 2.25rem;
    height: 2.25rem;
    padding: 0;
    font-size: 1.25rem;
}
.lpjguess-picker-dropdown .selectize-dropdown-content {
    max-height: min(30rem, 55vh);
}
"""


@module.ui
def picker_ui(label: str, item: str):
    return ui.tags.fieldset(
        ui.tags.style(_STYLE),
        ui.tags.legend(label, class_="form-label float-none fs-6"),
        ui.output_ui("rows"),
        ui.input_action_button("add", f"+ Add {item}", disabled=True, class_="btn-sm"),
        class_="lpjguess-picker",
    )


@module.server
def picker_server(input: Inputs, output: Outputs, session: Session,
                  choices: Callable[[], tuple[str, ...]], *, item: str, preferred: str,
                  observations: ObservationRegistry | None = None, keep_missing: bool = False):
    # IDs survive removal of earlier rows. Never reuse a removed input's browser value.
    ids = count()
    values = reactive.value[dict[int, str]]({})
    selected = reactive.value[tuple[str, ...]](())

    @reactive.effect
    def sync():
        available = choices()
        current = values.get()
        updated = {}
        for key, previous in current.items():
            remove = f"remove_{key}"
            if remove in input and input[remove]():
                continue
            field = f"choice_{key}"
            value = (input[field]() if field in input else None) or previous
            if value != previous and (value in current.values() or value in updated.values()):
                value = previous
            if value in available or (keep_missing and value == previous):
                updated[key] = value
            elif not previous:
                updated[key] = ""

        chosen = tuple(value for value in updated.values() if value)
        if not chosen and available:
            chosen = (preferred if preferred in available else available[0],)
            updated = {next(ids): chosen[0]}
        remaining = set(available).difference(chosen)
        if not remaining:
            updated = {key: value for key, value in updated.items() if value}
        if current != updated:
            values.set(updated)
        if chosen != selected.get():
            selected.set(chosen)
        ui.update_action_button("add", disabled=not remaining or "" in updated.values())

    @reactive.effect
    @reactive.event(input.add)
    def add():
        current = values.get()
        if "" not in current.values() and set(choices()).difference(current.values()):
            values.set({**current, next(ids): ""})

    @render.ui
    def rows():
        current = values.get()
        available = choices()
        taken = set(current.values()) - {""}
        controls = []
        for index, (key, value) in enumerate(current.items(), 1):
            options = [option for option in available if option == value or option not in taken]
            if value and value not in options:
                options.append(value)
            labels = (output_choices(options, observations) if item == "output"
                      else {option: option for option in options})
            if not value:
                labels = {"": f"Choose {item}…", **labels}
            field = ui.input_selectize(
                f"choice_{key}", ui.span(f"{item.title()} {index}", class_="visually-hidden"),
                labels, selected=value, width="100%",
                options={"dropdownClass": "lpjguess-picker-dropdown", "plugins": ["auto_position"],
                         "onDelete": ui.js_eval("function () { return false; }")},
            )
            remove = None
            if not value or len(taken) > 1:
                description = f"Remove {item} {value}" if value else f"Cancel adding {item}"
                remove = ui.input_action_button(f"remove_{key}", "×", title=description,
                                                class_="lpjguess-remove", **{"aria-label": description})
            controls.append(ui.div(field, remove, class_="d-flex align-items-center gap-2 mb-2"))
        return ui.TagList(*controls)

    return selected.get
