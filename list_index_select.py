from comfy_api.latest import io

MAX_LISTS = 16

class PickFromListMulti(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        template = io.Autogrow.TemplatePrefix(
            input=io.AnyType.Input("value"),
            prefix="value",
            min=1,
            max=MAX_LISTS,
        )
        return io.Schema(
            node_id="PickFromListMulti",
            display_name="pick from list (multi)",
            category="utilities/logic",
            description="Wählt aus jeder verbundenen Liste die Items der per String-Index angegebenen Positionen aus (z.B. \"1,3\"), eine neue Liste pro Socket. Leerer Index reicht alle Listen unverändert durch.",
            search_aliases=["pick", "select", "choose", "index", "list", "multi"],
            is_input_list=True,
            inputs=[
                io.Autogrow.Input("values", template=template),
                io.String.Input(
                    "index",
                    optional=True,
                    default="",
                    tooltip="Kommagetrennte Indizes, 0-basiert, Reihenfolge der Ausgabe entspricht der Eingabe (\"4,3\" dreht um). Leer = alle Items durchreichen.",
                ),
            ],
            outputs=[io.AnyType.Output(f"out{i}", is_output_list=True) for i in range(MAX_LISTS)],
        )

    @classmethod
    def _parse_index(cls, index):
        # mit is_input_list kommt der Widget-Wert als Batch-Liste ("1,2" -> ["1,2"])
        if isinstance(index, (list, tuple)):
            index = index[0] if index else None
        if index is None:
            return None
        raw = str(index).strip()
        if not raw:
            return None
        indices = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                raise ValueError(f'pick from list (multi): Leeres Element in Index "{index}"')
            try:
                value = int(part)
            except ValueError:
                raise ValueError(f'pick from list (multi): Index "{part}" ist keine ganze Zahl')
            if value < 0:
                raise ValueError(f'pick from list (multi): Negative Indizes sind nicht erlaubt ({part})')
            indices.append(value)
        return indices

    @classmethod
    def execute(cls, values: io.Autogrow.Type, index: str = "", *args, **kwargs) -> io.NodeOutput:
        names, lists = [], []
        for name in sorted(values, key=lambda n: int(n[len("value"):])):
            value = values[name]
            if value is None or value == [None]:
                # Socket nicht verbunden (Autogrow-Lücke liefert [None] oder None)
                continue
            if not isinstance(value, list):
                raise ValueError(f'pick from list (multi): Socket {name} enthält {type(value).__name__}, erwartet wird eine Liste (z.B. aus Create List)')
            names.append(name)
            lists.append(value)
        if not lists:
            raise ValueError("pick from list (multi): keine Listen verbunden")

        indices = cls._parse_index(index)
        if indices is None:
            outputs = lists
        else:
            outputs = []
            for name, items in zip(names, lists):
                picked = []
                for i in indices:
                    if i < 0:
                        raise ValueError(f'Negative Index {i} ist nicht erlaubt (z.B. -1)')
                    if i >= len(items):
                        raise ValueError(f'Index {i} außerhalb der Liste an Socket {name} (Länge {len(items)})')
                    picked.append(items[i])
                outputs.append(picked)
        # Leere Sockets mit [] polstern: Outputs sind is_output_list=True,
        # None würde im Executor zu extend(None) -> TypeError fuehren.
        outputs += [[]] * (MAX_LISTS - len(outputs))
        return io.NodeOutput(*outputs)
