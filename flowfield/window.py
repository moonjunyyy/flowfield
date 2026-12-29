"""The window: the fluid as it moves, its story under it, the settings beside it."""
from m00nny_utils.gui.window import Window

from . import model


class Program(Window):
    def __init__(self, settings):
        super().__init__(settings, "A fluid of mean velocity and heat", x_label="Time", y_label="In the box")
        self._fluid = None
        self.changed(["grid"])

    def changed(self, names):
        if set(names) == {"show"} and self._fluid is not None:
            self.submit("look", lambda: self.field(model.plane(self._fluid, self.settings.show)))
        else:
            _settings = self.settings
            self.submit("run", lambda: self.play(_settings))

    def play(self, settings):
        try:
            model.story(settings, self.seen, self.cancelled)
        except FloatingPointError as _error:
            self.status(str(_error))

    def seen(self, fluid, rows):
        self._fluid = fluid
        self.field(model.plane(fluid, self.settings.show))
        self.curves(model.curves(rows))
        self.status(model.report(rows))


def run(settings):
    Program(settings).run()
    return 0
