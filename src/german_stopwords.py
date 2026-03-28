"""German stop words for TF-IDF (subset aligned with common NLP lists)."""

# BSD-compatible list; suitable for filtering function words in German text.
GERMAN_STOP_WORDS: frozenset[str] = frozenset(
    """
    aber alle allem allen aller alles als also am an ander andere anderen anderem
    anderer anderes auch auf aus bei bin bis bist da damit dann das dasselbe dazu
    daß dein deine dem dementsprechend demgegenüber demgemäß den denn denselben
    der derer derjenige derjenigen derzeit des deshalb dessen desto deswegen
    dich die diejenige diejenigen dies diese dieselbe dieselben diesem diesen
    dieser dieses dir doch dort durch du durchaus dürfen durfte e ein eine einem
    einen einer eines einig einige einigem einigen einiger einiges einmal er
    ernst es etwas euch euer eure eurem euren eurer eures für gegen gewesen hab
    habe haben hat hatte hatten hier hin hinter ich ihm ihn ihnen ihr ihre ihrem
    ihren ihrer ihres im in indem ins ist ja jede jedem jeden jeder jedes jener
    jenes jetzt kann kein keine keinem keinen keiner keines können könnte machen
    man manche manchem manchen mancher manches mein meine meinem meinen meiner
    meines mich mir mit muss musste nach nachdem nein nicht nichts noch nun nur
    ob oder ohne sehr sein seine seinem seinen seiner seines selbst sich sie sind
    so solche solchem solchen solcher solches soll sollen sollte sondern sonst
    soweit sowie sowohl um und uns unser unserem unseren unserer unseres unter viel vom
    von vor während war waren warst was weg weil weiter welche welchem welchen
    welcher welches wenn werde werden wie wieder will wir wird wirst wo wollen
    wollte würde würden zu zum zur zwar zwischen über
    """.split()
)
