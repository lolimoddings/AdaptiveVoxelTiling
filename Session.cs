using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using Sandbox.Definitions;
using Sandbox.Game.Entities;
using Sandbox.ModAPI;
using VRage.Game;
using VRage.Game.Components;
using VRage.ModAPI;
using VRageMath;

namespace AdaptiveVoxelTiling
{
    // Client only. The voxel shader adds each cell's storage-space offset to the texture coordinates in float, which on
    // large voxel maps such as planets snaps them to blocks of the float spacing there. Only the first texture level
    // skips that offset, so its range (InitialDistance) is pushed out to where those blocks shrink to two pixels in the
    // unzoomed view: for the voxel maps holding the camera, its position in their storage, the viewport and the field
    // of view setting. That includes vanilla planets: the far half of a 120 km one (storage 2^18) has 1.6 cm blocks,
    // which need 12 at 1080p and 16 at 1440p. Zoom is left out on purpose: it enlarges these blocks and those of the
    // game alone alike, while the game alone starts the 1.6 cm blocks of vanilla planets at 5 to 11 px already (1080p
    // to 1440p).
    //
    // Every further level distance is InitialDistance times powers of DistanceMultiplier, and the Far textures switch in
    // at those levels, so raising InitialDistance alone moves every handover out towards the horizon. Refit lays the
    // levels past the first one out again so that they hand over where the original ones do.
    //
    // Without the offset the first level's coordinates also restart in every render cell, so a raised first level gets a
    // period dividing 16 m, which every cell size is a multiple of: at most 7% off for vanilla materials. High quality's
    // random tiling still jumps at cell borders; fitting it too would change every level.
    [MySessionComponentDescriptor(MyUpdateOrder.AfterSimulation)]
    public class Session : MySessionComponentBase
    {
        // Larger values make far views sample the full near textures, which is heavier on the GPU
        private const float Cap = 2048f;

        // Ticks the target must stay lower before the setting goes down
        private const int LowerDelayTicks = 600;

        // How the voxel shader reads each tiling setup (TriplanarSampling.hlsli), in the order they serialize. High
        // quality reads StandardTilingSetup: it multiplies InitialScale, InitialDistance and ScaleMultiplier by 2 and
        // DistanceMultiplier by 4 (TILING_MULTIPLIER) and blends each level into the next over its last 0.75
        // (NEARFAR_TRANSITION_LENGTH). Medium and low quality read SimpleTilingSetup as it is and blend over 0.3 and
        // 0.1; the layout fitted for medium quality serves low quality as well.
        //
        // The last value is the share of the high quality InitialDistance each setup gets. Medium and low quality take
        // InitialDistance as it is where high quality doubles it, and blend the offset texture in from 0.7 (medium) and
        // 0.9 (low) of that instead of from 0.25 of the doubled value, 0.5 of the setting. So 0.5 / 0.7 of the high
        // quality distance moves the blocks just as far out, also enough for low quality.
        private static readonly Setup[] Setups =
        {
            new Setup("StandardTilingSetup", new double[] { 2, 2, 2, 4 }, 0.75, 1),
            new Setup("SimpleTilingSetup", new double[] { 1, 1, 1, 1 }, 0.3, 0.5f / 0.7f)
        };

        // Refit tries ratios of level distances (shader units) evenly in log from MinRatio to MaxRatio, and compares the
        // periods at samples evenly in log from the first level out to the horizon. Twice as many ratios and samples
        // bring the periods only 1.5% closer to the original on average, for four times the work. The shader takes at
        // most 17 steps past the first level (GetNearestDistanceAndScaleLoop), so Levels level distances hold every level
        // it reaches.
        private const int Ratios = 60;
        private const double MinRatio = 1.8, MaxRatio = 40;
        private const int Samples = 50;
        private const double Horizon = 2e6;
        private const int Levels = 18;

        // log2 of the period a flat Far3 color counts as, longer than any texture period
        private const double FlatLog = 24;

        // The property elements of a tiling setup in the order they serialize, after the fields they write, so they are
        // the values that deserialize last. Far k (0 to 2) keeps its period at FarScale + 2k, its distance at
        // FarDistance + 2k.
        private static readonly string[] Properties = { "InitialScale", "InitialDistance", "ScaleMultiplier", "DistanceMultiplier", "Far1Scale", "Far1Distance", "Far2Scale", "Far2Distance", "Far3Scale", "Far3Distance" };
        private const int InitialScale = 0, InitialDistance = 1, ScaleMultiplier = 2, DistanceMultiplier = 3, FarScale = 4, FarDistance = 5;

        // Reused by Splice, which only runs on the game thread
        private static readonly StringBuilder Text = new StringBuilder();

        // Reused for the point query, which appends to it
        private static readonly List<MyVoxelBase> Voxels = new List<MyVoxelBase>();

        // In slot order, so slot 0 comes first
        private MyVoxelMaterialDefinition[] m_materials;

        // Whether each material's three texture sets are the same, read once
        private bool[] m_sameSets;

        // The tiling values per InitialDistance step, by material, setup and property, the only part of the render data
        // the mod writes: a push takes the rest as the definition holds it then, so whatever other mods set there
        // stays. Step 0 holds the values the definitions had when the world loaded, steps share its layout for every
        // material they leave as it is, and a step that raises nothing is step 0 itself.
        private readonly Dictionary<float, double[][][]> m_steps = new Dictionary<float, double[][][]>();

        // Every world load rebuilds the render materials from definitions it loads anew, so they start at step 0
        private float m_applied;
        private int m_lowerTicks;

        // Runs while the world loads
        public override void BeforeStart()
        {
            if (MyAPIGateway.Utilities.IsDedicated)
                return;

            // A paused single player game still flies the spectator camera, and while paused the game only updates
            // components that ask for it
            UpdateOnPause = true;

            m_materials = MyDefinitionManager.Static.GetVoxelMaterialDefinitions().OrderBy(def => def.Index).ToArray();
            m_sameSets = new bool[m_materials.Length];
            var originals = new double[m_materials.Length][][];
            for (var i = 0; i < m_materials.Length; i++)
            {
                var xml = MyAPIGateway.Utilities.SerializeToXML<object>(m_materials[i].RenderParams);
                originals[i] = Read(xml);
                m_sameSets[i] = SameTextureSets(xml);
            }

            m_steps[0] = originals;

            // Every distance Target can return for the current field of view setting and viewport, built while loading so
            // that no frame waits on Refit, which makes up to ~0.2 MB of garbage for a step that raises every material
            // (measured in game). Spacings are the powers of two from Spacing(1) up, the cap ends them. Only a later change
            // of either setting builds steps in flight, each on its first use.
            var pixel = Pixel(MyAPIGateway.Session.Camera, MyAPIGateway.Session.Config.FieldOfView);
            for (var q = Spacing(1); q / pixel < Cap; q *= 2)
                Step((float)(q / pixel));

            Step(Cap);
        }

        // Every tick: the whole check allocates nothing (measured in game). The target only moves with the voxel maps
        // holding the camera, its position in their storage, the viewport and the field of view setting, so it rarely
        // changes.
        public override void UpdateAfterSimulation()
        {
            if (m_materials == null)
                return;

            // The field of view setting in radians: what the game itself restores after every zoom (camera blocks,
            // turrets, searchlights, jump effect; iron sights only zoom on top of it), including the 60 and 50 degree
            // defaults of wider screens
            var target = Target(MyAPIGateway.Session.Camera, MyAPIGateway.Session.Config.FieldOfView);
            if (target < m_applied && ++m_lowerTicks < LowerDelayTicks)
                return;

            m_lowerTicks = 0;
            if (target != m_applied)
                Apply(target);
        }

        // 0 outside every voxel map's storage; otherwise, the distance the blocks need. Spacings are powers of two, so
        // for one field of view and viewport these are a few fixed steps without rounding. The game's AABB tree of
        // voxel maps answers which storages hold the camera, no cache of them is kept here: they can be spawned, closed
        // or jumped to at any time. Storage cubes of moons can overlap a larger planet's surface, so every voxel map
        // holding the camera counts and the largest need wins. Asteroids count too: mods can make them just as large,
        // and those of the game only need steps that raise nothing.
        private static float Target(IMyCamera camera, float fov)
        {
            var position = camera.WorldMatrix.Translation;
            var pixel = Pixel(camera, fov);

            var point = new BoundingBoxD(position, position);
            Voxels.Clear();
            MyGamePruningStructure.GetAllVoxelMapsInBox(ref point, Voxels);
            double needed = 0;
            foreach (var voxel in Voxels)
            {
                // Physics sectors of a planet are voxel maps of their own, but its ground is drawn by the planet
                if (voxel.RootVoxel != voxel)
                    continue;

                // The render lays cells out along the voxel map's own axes from its left bottom corner. The game
                // creates planets unturned, asteroids may be turned.
                var p = Vector3D.TransformNormal(position - voxel.PositionLeftBottomCorner, voxel.PositionComp.WorldMatrixNormalizedInv);

                // Visible ground within the reach of the blocks is near the camera, so its storage coordinates are at
                // most the camera's plus that reach. The float spacing only grows with a coordinate, so it is largest at
                // the camera's largest coordinate plus the reach. Past a power of two the spacing doubles, and those
                // blocks stay above two pixels up to the camera's spacing / pixel away, so that is the reach.
                var largest = p.Max();
                var reach = Spacing(largest) / pixel;
                var q = Spacing(largest + reach);

                // High quality shaders blend the offset texture in from half of InitialDistance
                needed = Math.Max(needed, q / pixel);
            }

            // No references to voxel maps outlive the query
            Voxels.Clear();
            return (float)Math.Min(Cap, needed);
        }

        // Height of one pixel at unit distance for the field of view fov
        private static double Pixel(IMyCamera camera, float fov) => 2 * Math.Tan(fov / 2) / camera.ViewportSize.Y;

        // Distance between neighboring floats at x
        private static double Spacing(double x) => x < 1 ? 0 : Math.Pow(2, Math.Floor(Math.Log(x, 2) + 1e-9) - 23);

        // A switch that changes every material makes ~4.5 MB of garbage here on the XML (measured in game)
        private void Apply(float distance)
        {
            var layouts = Step(distance);
            var current = m_steps[m_applied];
            m_applied = distance;

            // Steps that raise nothing share step 0, so there is nothing to push between them
            if (layouts == current)
                return;

            // A single material update writes its foliage into slot 0 on the render side, so slot 0 goes last whether
            // this switch changes it or not: the materials are in slot order and the walk runs backwards
            for (var i = m_materials.Length - 1; i >= 0; i--)
            {
                var def = m_materials[i];

                // Materials this switch leaves as they are keep what they have
                var changed = layouts[i] != current[i];

                // The tiling values go into the render data as the definition holds it now, whoever set the rest
                if (changed)
                    def.RenderParams = FromXml(def.RenderParams, Splice(MyAPIGateway.Utilities.SerializeToXML<object>(def.RenderParams), layouts[i]));

                if (changed || i == 0)
                    def.UpdateVoxelMaterial();
            }
        }

        // The tiling values of every material for one step, built on its first use. Materials it leaves as they are keep
        // their step 0 layout, and a step that raises nothing is step 0 itself.
        private double[][][] Step(float distance)
        {
            double[][][] layouts;
            if (m_steps.TryGetValue(distance, out layouts))
                return layouts;

            var originals = m_steps[0];
            layouts = new double[m_materials.Length][][];
            for (var i = 0; i < m_materials.Length; i++)
            {
                var layout = new double[Setups.Length][];
                for (var s = 0; s < Setups.Length; s++)
                    layout[s] = Refit(originals[i][s], m_sameSets[i], distance, Setups[s]);

                layouts[i] = Shared(layout, originals[i]);
            }

            layouts = Shared(layouts, originals);
            m_steps[distance] = layouts;
            return layouts;
        }

        // original where items has the same elements, so that whatever a step leaves as it is stays shared with step 0
        private static T[] Shared<T>(T[] items, T[] original) => items.SequenceEqual(original) ? original : items;

        // The property values of a tiling setup with InitialDistance raised to its share of distance, InitialScale
        // fitted and the levels past it laid out again, or the same array where it stays as it is. setup says how the
        // shader reads it, sameSets whether the material's three texture sets are the same.
        //
        // Every ratio of level distances tried gives each new level what the original shows at its distance: Far
        // textures by moving their distances, the level textures by a ScaleMultiplier fitted to their periods or, where
        // the setup uses no Far textures and the three texture sets are the same, by Far1 and Far2 carrying the periods
        // of the second and third level. The layout whose periods stay closest to the original from the first level out
        // to the horizon wins. Raising InitialDistance alone competes too, so no setup ends up worse than that.
        private static double[] Refit(double[] original, bool sameSets, float distance, Setup setup)
        {
            var multiplier = setup.Multiplier;
            distance *= setup.Factor;
            if (original[InitialDistance] >= distance)
                return original;

            // Where the levels grow no coarser or no farther, the ground past the first level mostly shows no pattern:
            // periods shrink below a pixel, or the shader's 17 steps run out short of the first level distance and keep
            // one period past it. Raising the first level would paint its texture over that ground, unseen by the score
            // below, which samples from the new first level on. Such a setup keeps the blocks in its first level's blend.
            if (original[ScaleMultiplier] * multiplier[ScaleMultiplier] <= 1 || original[DistanceMultiplier] * multiplier[DistanceMultiplier] <= 1)
                return original;

            // The periods the original shows at samples evenly in log from the new first level out to the horizon
            var ladder = new Ladder(setup);
            var first = distance * multiplier[InitialDistance];
            var samples = new double[Samples];
            var target = new double[Samples];
            ladder.Set(original);
            for (var i = 0; i < Samples; i++)
            {
                samples[i] = first * Math.Pow(Horizon / first, (i + 0.5) / Samples);
                target[i] = ladder.Period(samples[i]);
            }

            var values = (double[])original.Clone();
            values[InitialDistance] = distance;

            // The finer of the first and second level's periods (some materials make the first a flat layer), quantized
            // to divide 16 m
            var period = Math.Min(original[InitialScale] * multiplier[InitialScale], original[ScaleMultiplier] * multiplier[ScaleMultiplier]);
            values[InitialScale] = (period > 0 && period <= 16 ? 16 / Math.Round(16 / period) : period) / multiplier[InitialScale];
            var best = (double[])values.Clone();
            var bestScore = double.PositiveInfinity;
            Beats(ladder, best, samples, target, ref bestScore);
            var pinnable = original[FarDistance] <= 0 && original[FarDistance + 2] <= 0 && original[FarDistance + 4] <= 0 && sameSets;
            var levels = new double[Levels];
            var configs = new int[Levels];
            var logs = new double[Levels];
            for (var r = 0; r <= Ratios; r++)
            {
                // What the original shows at each new level distance
                var w = MinRatio * Math.Pow(MaxRatio / MinRatio, (double)r / Ratios);
                ladder.Set(original);
                for (var j = 0; j < Levels; j++)
                {
                    levels[j] = j == 0 ? first : levels[j - 1] * w;
                    configs[j] = ladder.Dominant(levels[j], out logs[j]);
                }

                // Each Far texture switches in midway before the first level where the original shows it or a later one,
                // clear of the rounding in the shader's float products
                values[DistanceMultiplier] = w / multiplier[DistanceMultiplier];
                for (var far = 0; far < 3; far++)
                {
                    var level = 0;
                    while (level < Levels && configs[level] <= far)
                        level++;

                    values[FarScale + 2 * far] = original[FarScale + 2 * far];
                    values[FarDistance + 2 * far] = original[FarDistance + 2 * far] > 0 ? first * Math.Pow(w, level - 0.5) : original[FarDistance + 2 * far];
                }

                // Level j past the first has period Z^(j + 1), fitted in log to the levels left to the level textures
                double sum = 0, weight = 0;
                for (var j = 0; j < Levels && levels[j] < Horizon; j++)
                {
                    if (configs[j] != 0)
                        continue;

                    sum += (j + 1) * logs[j];
                    weight += (j + 1) * (j + 1);
                }

                values[ScaleMultiplier] = weight > 0 ? Math.Pow(2, sum / weight) / multiplier[ScaleMultiplier] : original[ScaleMultiplier];
                if (Beats(ladder, values, samples, target, ref bestScore))
                    Array.Copy(values, best, best.Length);

                if (!pinnable)
                    continue;

                // All three sets show the level textures, so Far1 and Far2 can carry the periods of levels two and three
                values[ScaleMultiplier] = Math.Pow(2, logs[0]) / multiplier[ScaleMultiplier];
                for (var far = 0; far < 2; far++)
                {
                    values[FarScale + 2 * far] = Math.Pow(2, logs[far + 1]);
                    values[FarDistance + 2 * far] = first * Math.Pow(w, far + 0.5);
                }

                if (Beats(ladder, values, samples, target, ref bestScore))
                    Array.Copy(values, best, best.Length);
            }

            return best;
        }

        // Whether values beat bestScore, which then takes their score: how many doublings the periods they show at the
        // samples are off target on average, a flat color included. Past bestScore the exact sum no longer matters, so
        // it stops there, and NaN from a broken setup never wins.
        private static bool Beats(Ladder ladder, double[] values, double[] samples, double[] target, ref double bestScore)
        {
            ladder.Set(values);
            var sum = 0.0;
            for (var i = 0; i < samples.Length && sum <= bestScore * samples.Length; i++)
                sum += Math.Abs(ladder.Period(samples[i]) - target[i]);

            var score = sum / samples.Length;
            if (!(score < bestScore - 1e-9))
                return false;

            bestScore = score;
            return true;
        }

        // Whether the three texture sets name the same textures, as for a material without Far or separate Y textures
        private static bool SameTextureSets(string xml)
        {
            var open = xml.IndexOf("<TextureSets>", StringComparison.Ordinal);
            var sets = xml.Substring(open, xml.IndexOf("</TextureSets>", open, StringComparison.Ordinal) - open).Split(new[] { "<TextureSet>" }, StringSplitOptions.None);
            return sets.Length == 4 && sets[2].Trim() == sets[1].Trim() && sets[3].Trim() == sets[1].Trim();
        }

        // How the shader reads a tiling setup, see Setups
        private sealed class Setup
        {
            // The setup's element in the render data XML
            public readonly string Name;

            // TILING_MULTIPLIER of the first four properties, by property index
            public readonly double[] Multiplier;

            // NEARFAR_TRANSITION_LENGTH
            public readonly double Blend;

            // The share of the high quality InitialDistance the setup gets
            public readonly float Factor;

            public Setup(string name, double[] multiplier, double blend, float factor)
            {
                Name = name;
                Multiplier = multiplier;
                Blend = blend;
                Factor = factor;
            }
        }

        // A material's tiling values in its render data XML, by setup and property
        private static double[][] Read(string xml)
        {
            var at = 0;
            var layout = new double[Setups.Length][];
            for (var s = 0; s < Setups.Length; s++)
                layout[s] = Read(xml, Setups[s].Name, ref at);

            return layout;
        }

        // The property values of the first tiling setup setup after at, which moves past them
        private static double[] Read(string xml, string setup, ref int at)
        {
            var values = new double[Properties.Length];
            for (var i = 0; i < values.Length; i++)
            {
                var open = Find(xml, setup, i, ref at);
                values[i] = ParseFloat(xml.Substring(open, at - open));
            }

            return values;
        }

        // Render data XML with the layout's tiling values put in, formatted as XmlSerializer writes floats so that the
        // values that stay come out as they went in
        private static string Splice(string xml, double[][] layout)
        {
            var at = 0;
            Text.Clear();
            for (var s = 0; s < Setups.Length; s++)
                Splice(xml, Setups[s].Name, layout[s], ref at);

            return Text.Append(xml, at, xml.Length - at).ToString();
        }

        // Appends the XML from at with the property values of the first tiling setup setup after at replaced by values,
        // at moving past them
        private static void Splice(string xml, string setup, double[] values, ref int at)
        {
            for (var i = 0; i < values.Length; i++)
            {
                var from = at;
                var open = Find(xml, setup, i, ref at);
                Text.Append(xml, from, open - from).Append(FormatFloat((float)values[i]));
            }
        }

        // Where the value of property i of the first tiling setup setup after at starts, at moving to its end tag. The
        // property elements of a setup follow its start tag in the order of Properties.
        private static int Find(string xml, string setup, int i, ref int at)
        {
            if (i == 0)
                at = xml.IndexOf("<" + setup + ">", at, StringComparison.Ordinal);

            var name = Properties[i];
            var open = xml.IndexOf("<" + name + ">", at, StringComparison.Ordinal) + name.Length + 2;
            at = xml.IndexOf("</" + name + ">", open, StringComparison.Ordinal);
            return open;
        }

        // Floats as XmlSerializer writes and reads them (XmlConvert, which mods may not call): infinities are INF and -INF,
        // which float.Parse rejects and ToString writes as Infinity
        private static float ParseFloat(string text) => text == "INF" ? float.PositiveInfinity : text == "-INF" ? float.NegativeInfinity : float.Parse(text, CultureInfo.InvariantCulture);

        private static string FormatFloat(float value) => float.IsPositiveInfinity(value) ? "INF" : float.IsNegativeInfinity(value) ? "-INF" : value.ToString("R", CultureInfo.InvariantCulture);

        // A tiling setup as the shader walks it (GetNearestDistanceAndScaleLoop, SampleTriplanar and
        // SampleTriplanarDistance in TriplanarSampling.hlsli), in shader units with periods as log2. Level 0 shows the
        // level textures up to the first level distance, each further level multiplies distance and period by the
        // distance and scale multipliers, and each Far texture replaces them at every level from its distance on, judged
        // by the distance of the level, not of the pixel. Far3 swaps the color for Far3Color; high and medium quality
        // still sample normal and gloss (high also the extension texture) from the Far2 set at Far3Scale. It counts as
        // flat all the same: the color is what changes, and Far3Scale is never refitted, so the rest matches where both
        // layouts show Far3. After Set the distances asked for rise from call to call, so the walk only goes forward.
        private sealed class Ladder
        {
            private readonly double[] m_multiplier;
            private readonly double m_blend;
            private readonly double[] m_far = new double[3], m_farLog = new double[3];
            private double m_w, m_zLog, m_lower, m_upper, m_lowerLog, m_upperLog;
            private int m_steps;

            public Ladder(Setup setup)
            {
                m_multiplier = setup.Multiplier;
                m_blend = setup.Blend;
            }

            // Takes the property values of a tiling setup and starts the walk over
            public void Set(double[] values)
            {
                m_w = values[DistanceMultiplier] * m_multiplier[DistanceMultiplier];
                m_zLog = Math.Log(values[ScaleMultiplier] * m_multiplier[ScaleMultiplier], 2);
                for (var far = 0; far < 3; far++)
                {
                    m_far[far] = values[FarDistance + 2 * far];
                    m_farLog[far] = Math.Log(values[FarScale + 2 * far], 2);
                }

                m_lower = 0;
                m_upper = values[InitialDistance] * m_multiplier[InitialDistance];
                m_lowerLog = Math.Log(values[InitialScale] * m_multiplier[InitialScale], 2);
                m_upperLog = m_zLog;
                m_steps = 0;
            }

            // log2 of the period the blend shows at distance d
            public double Period(double d)
            {
                var t = Advance(d);
                int config;
                return (1 - t) * Shown(m_lower, m_lowerLog, out config) + t * Shown(m_upper, m_upperLog, out config);
            }

            // What dominates the blend at distance d, 0 for the level textures and 1 to 3 for Far1 to Far3, with log2 of
            // its period
            public int Dominant(double d, out double log)
            {
                int config;
                log = Advance(d) <= 0.5 ? Shown(m_lower, m_lowerLog, out config) : Shown(m_upper, m_upperLog, out config);
                return config;
            }

            // Steps up to the levels around d, at most as many steps as the shader takes, and returns the share of the
            // upper level in the blend at d
            private double Advance(double d)
            {
                while (m_upper < d && m_steps < Levels - 1)
                {
                    m_lower = m_upper;
                    m_lowerLog = m_upperLog;
                    m_upper *= m_w;
                    m_upperLog += m_zLog;
                    m_steps++;
                }

                return Math.Min(1, Math.Max(0, ((d - m_lower) / (m_upper - m_lower) - (1 - m_blend)) / m_blend));
            }

            // log2 of the period a sample at level distance level shows, the level textures having period 2^levelLog.
            // Later Far textures override earlier ones, as in the shader.
            private double Shown(double level, double levelLog, out int config)
            {
                config = 0;
                var log = levelLog;
                for (var far = 0; far < 3; far++)
                {
                    if (m_far[far] > 0 && level >= m_far[far])
                    {
                        config = far + 1;
                        log = m_farLog[far];
                    }
                }

                return config == 3 ? FlatLog : log;
            }
        }

        // The render data type is not whitelisted, the generic parameter carries it without naming it
        private static T FromXml<T>(T _, string xml) => MyAPIGateway.Utilities.SerializeFromXML<T>(xml);
    }
}
