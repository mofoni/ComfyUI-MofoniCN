import re

class PlaceholderReplacer:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                # Der einzeilige Platzhalter-String oben
                "placeholder_string": ("STRING", {
                    "default": "woman with <<haircolour:blonde>> hair sitting on a bench <<location:at the beach>>"
                }),
                "input_string": ("STRING", {
                    "multiline": True,
                    "default": "closeup of a <<haircolour>> woman <<location>>"
                }),
            },
        }

    # Rückgabetypen auf zwei Strings erweitert
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "cleaned_placeholder_string")
    FUNCTION = "replace_placeholders"

    # Bestimmt, wo die Node im ComfyUI-Menü / in der Seitenleiste erscheint
    CATEGORY = "own custom nodes"

    def replace_placeholders(self, input_string, placeholder_string):
        placeholder_map = {}
        temp_string = placeholder_string

        # Schritt 1: Iteratives Parsen des placeholder_string (von innen nach außen)
        # Findet tief verschachtelte Definitionen und bereinigt deren Werte schrittweise.
        # re.DOTALL sorgt dafür, dass der Punkt (.) auch Zeilenumbrüche (\n) matcht.
        max_depth = 100
        for _ in range(max_depth):
            # Finde den am tiefsten verschachtelten <<...>> Block (der keine weiteren << oder >> enthält)
            # Nutzt re.DOTALL, um Zeilenumbrüche innerhalb von << >> zu unterstützen
            match = re.search(r"<<((?:(?!<<|>>).)*)>>", temp_string, re.DOTALL)
            if not match:
                break

            inner_content = match.group(1)
            if ":" in inner_content:
                # Es handelt sich um eine Definition: <<key:value>>
                parts = inner_content.split(":", 1)
                key = parts[0].strip()
                val = parts[1].strip()
                placeholder_map[key] = val
                # Ersetze die Definition mit ihrem bereinigten Wert im Arbeits-String
                temp_string = temp_string[:match.start()] + val + temp_string[match.end():]
            else:
                # Es handelt sich um eine einfache Referenz: <<key>>
                key = inner_content.strip()
                if key in placeholder_map:
                    val = placeholder_map[key]
                    temp_string = temp_string[:match.start()] + val + temp_string[match.end():]
                else:
                    # Maskiere unaufgelöste Referenzen temporär, um äußere Elemente weiter parsen zu können
                    masked = f"__MASKED_REF_{key}__"
                    temp_string = temp_string[:match.start()] + masked + temp_string[match.end():]

        # Schritt 2: Maskierungen in den extrahierten Werten und im bereinigten String wieder aufheben
        # Dadurch bleiben unaufgelöste Referenzen sauber im Originalformat <<key>> erhalten
        def unmask(text):
            for _ in range(10):
                new_text = re.sub(r"__MASKED_REF_(.*?)__", r"<<\1>>", text, flags=re.DOTALL)
                if new_text == text:
                    break
                text = new_text
            return text

        cleaned_placeholder_string = unmask(temp_string)

        for k, v in placeholder_map.items():
            placeholder_map[k] = unmask(v)

        # Schritt 3: Rekursive Ersetzung der Platzhalter im input_string
        result_string = input_string
        for _ in range(max_depth):
            # Findet alle Vorkommen von <<platzhalter>> im aktuellen Zustand des result_string
            placeholders_to_replace = re.findall(r"<<((?:(?!<<|>>).)*)>>", result_string, re.DOTALL)
            if not placeholders_to_replace:
                break

            replaced_any = False
            for key in placeholders_to_replace:
                key_stripped = key.strip()
                if key_stripped in placeholder_map:
                    target = f"<<{key}>>"
                    result_string = result_string.replace(target, placeholder_map[key_stripped])
                    replaced_any = True

            if not replaced_any:
                # Stoppe bei unauflösbaren Schleifen
                break

        return (result_string, cleaned_placeholder_string)
