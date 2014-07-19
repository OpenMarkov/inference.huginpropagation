/*
 * Copyright 2013 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import org.openmarkov.core.exception.*;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.inference.huginPropagation.action.RemoveMarkovNetNodeEdit;

import java.util.*;


/**
 * This class implements an algorithm to create a Strong Junction Tree
 * from a Markov Network.
 *
 * @author artasom
 * @version 1.0
 */


public class JunctionTreeForest extends ClusterForest {

    // Attributes
    /**
     * It is a variable that exists during the construction of the
     * <code>JunctionTreeForest</code>. It is the collection of the cliques waiting to
     * be assigned a parent in the <code>JunctionTreeForest</code>. Each clique comes
     * with its separator to the variables remaining in the MarkovNet. It is
     * implemented as a <code>HashMap</code> using the first separator variable
     * as a key.
     */
    protected Map<Variable, List<JunctionTreeClique>> orphanCliques;
    /** Used to build the <code>ClusterForest</code>. */
    protected ProbNet                                   markovNet;


    /**
     * It is a variable that exists during the construction of the
     * <code>JunctionTreeForest</code>.
     * It is the junctionTreeCliques that are calculated after the
     * triangulation. This cliques need to be
     */
    // TODO: esf
    // private HashMap<Integer, ClusterOfVariables> junctionTreeCliques;

    // TODO: esf
    //To store the inverse partial order
    private List<Variable> inversePartialOrder;

    // Constructors
    /*
    * @param logFile <code>LogFile</code>.
            * @param pNESupport <code>PNESupport</code>.
            * @throws NotEnoughMemoryException
               * */

    /**
     * Creates a JunctionTreeForest for a Markov network
     * The <code>MarkovNet</code> received will be destroyed.
     *
     * @param markovNet <code>MarkovNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     */
    public JunctionTreeForest(ProbNet markovNet, EliminationHeuristic heuristic, ArrayList<Variable> decisionVariables)
            throws DoEditException,
            NonProjectablePotentialException,
            WrongCriterionException {
        super();
        int eliminationPosition = 1;
        this.markovNet = markovNet;
        // esf // this.logger = Logger.getLogger(JunctionTreeForest.class);
        orphanCliques = new HashMap<>();
        // store decision variables
        setDecisionVariables(decisionVariables);
        // empty variable elimination order
        emptyVariableEliminationOrder();
        // Get the first variable to delete
        Variable variableToDelete = heuristic.getVariableToDelete();
        // register the created heuristic as listener
        this.markovNet.getPNESupport().addUndoableEditListener(heuristic);
        while (variableToDelete != null) {
            addVariableEliminationOrder(variableToDelete);
            eliminationPosition++;
            removeMarkovNetNode(variableToDelete);
            variableToDelete = heuristic.getVariableToDelete();
        }
        // unregister heuristic
        this.markovNet.getPNESupport().removeUndoableEditListener(heuristic);
        // The markov network is optimized
        // From clusterforest -> cliqueforest
        convertClusterForestToCliqueForest();
    }

    // Constructors
    // * @param pNESupport <code>PNESupport</code>.

    /**
     * Create a <code>JunctionTreeForest</code> from a Markov network and an heuristic.
     * The Markov network received will be destroyed.
     *
     * @param markovNet  <code>MarkovNet</code>.
     * @param heuristic  <code>EliminationHeuristic</code>.
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws DoEditException
     * @precondition <code>queryVariables</code> must have at least one
     * variable.
     */
    public JunctionTreeForest(ProbNet markovNet,
                              EliminationHeuristic heuristic,
                              List<Node> queryNodes,
                              ArrayList<Variable> decisionVariables)
            throws ConstraintViolationException,
            CanNotDoEditException,
            NonProjectablePotentialException,
            WrongCriterionException,
            DoEditException {
        super();
        int eliminationPosition = 1;
        this.markovNet = markovNet;
        markovNet.marry(queryNodes);
        List<Node> probQueryNodes = queryNodes;
        orphanCliques = new HashMap<>();
        // store decision variables
        setDecisionVariables(decisionVariables);
        // empty variable elimination order
        emptyVariableEliminationOrder();
        // eliminate variables
        Variable variableToDelete = heuristic.getVariableToDelete();
        while (variableToDelete != null) {
            addVariableEliminationOrder(variableToDelete);
            eliminationPosition++;
            removeMarkovNetNode(variableToDelete);
            variableToDelete = heuristic.getVariableToDelete();
        }
        // If the query variables form a clique (containing no other variables)
        // they will remain in the graph when all the non-query variables
        // have been eliminated
        if (markovNet.getNumNodes() > 0) {
            removeMarkovNetNode(probQueryNodes.get(0).getVariable());
        }
        // The markov network is optimized
        // From clusterforest -> cliqueforest... (Another class ?!?!?!?!?!?!)
        convertClusterForestToCliqueForest();
    }

    /**
     * Optimizes the Strong Junction Tree
     * eliminating those groups not completely maximal
     */
    private void convertClusterForestToCliqueForest() {

        List<ClusterOfVariables> removedCliqueChildren;
        List<ClusterOfVariables> removedCliqueParents;
        ////List<Node> cliqueNeighbors = new ArrayList<Node>();
        List<Variable> cliqueVariables;
        List<Variable> cliqueNeighborVariables;
        List<ClusterOfVariables> junctionTreeCliques;
        junctionTreeCliques = getNodes();

        ClusterOfVariables absorbingNode;
        ClusterOfVariables absorbedNode;
        boolean absorbingParent;
        boolean neighbourChild;
        List<Variable> originalSeparatorVariables;
        List<Variable> updatedSeparatorVariables;
        List<ClusterOfVariables> rootCliques = super.getRootClusters();
        List<Variable> emptySeparator = new ArrayList<>();

        // TODO: check if the algorithm complies next assertion
        // in order not to rely in "order" from the leaves to the root, the
        // iteration works up towards down and down towards up.

        ////System.out.println("\nNodes (" + graph.getNodes ().size () + "):");

        for (ClusterOfVariables junctionTreeClique : junctionTreeCliques) {

            /*
            System.out.println("=======");
            System.out.println("\n  " + junctionTreeClique.toString());
            */
            cliqueVariables = junctionTreeClique.getVariables();

            // The neighbor nodes are iterated
            for (ClusterOfVariables junctionTreeCliqueNeighbor : getNeighbors(junctionTreeClique)) {

                /*
                System.out.println("******");
                System.out.println("junctionTreeCliqueNeighbor: " + junctionTreeCliqueNeighbor.toString());
                */
                cliqueNeighborVariables = junctionTreeCliqueNeighbor.getVariables();
                /*
                System.out.println("cliqueNeighborVariables: " + cliqueNeighborVariables);
                System.out.println("=======");
                */
                // We will check if the clique contains the neighbor
                if (cliqueVariables.containsAll(cliqueNeighborVariables)) {
                    absorbingNode = junctionTreeClique;
                    absorbedNode = junctionTreeCliqueNeighbor;
                } else if (cliqueNeighborVariables.containsAll(cliqueVariables)) {
                    absorbingNode = junctionTreeCliqueNeighbor;
                    absorbedNode = junctionTreeClique;
                } else {
                    absorbingNode = null;
                    absorbedNode = null;
                }

                if (absorbingNode != null && absorbedNode != null) {

                    ////System.out.println("Absorbing node \n  " + absorbingNode.getObject ().toString ());
                    ////System.out.println("Absorbed node \n  " + absorbedNode.getObject ().toString ());

                    absorbingParent = isParent(absorbedNode, absorbingNode);

                    removedCliqueChildren = absorbedNode.getChildren();
                    removedCliqueParents = absorbedNode.getParents();

                    // Absorbed Node Potentials are iterated
                    for (TablePotential absorbedNodePotential : absorbedNode.getAssignedPotentials()) {
                        // And added to the absorbing node prior potentials
                        absorbingNode.addPriorPotential(absorbedNodePotential);
                    }


                    // Whether the absorbing node absorbs a father or a children
                    // the child(ren) of the absorbed node become children of the absorbing one.

                    // In case a father is being absorbed, to avoid a link with itself,
                    // it is removed from the children list.
                    removedCliqueChildren.remove(absorbingNode);

                    // And then the links from the absorbing node to the children of the removed node
                    // are created
                    for (ClusterOfVariables removedCliqueSucessor : removedCliqueChildren) {
                        addLink(absorbingNode, removedCliqueSucessor, true);
                    }

                    // If the parent is being absorbed
                    if (absorbingParent) {
                        // this can have only one parent (this is a tree), but, in general,
                        // all the parents of the absorbed node will be parents of the absorbing node.
                        for (ClusterOfVariables removedCliquePredecessor : removedCliqueParents) {
                            addLink(removedCliquePredecessor, absorbingNode, true);
                        }
                    }

                    // There is chance that the node has to become root
                    if (rootCliques.contains(absorbedNode)) {
                        // The absorbed node is removed from the root group
                        removeClusterAsRoot(absorbedNode);
                        // The new root has no separators
                        absorbingNode.setSeparatorVariables(emptySeparator);
                        // And then is set as root
                        setClusterAsRoot(absorbingNode);
                    }

                    // If the absorbed node is the juncion tree clique that is being treated
                    // the absorbing node will be used instead, to check the remaining neighbours
                    if (absorbedNode.equals(junctionTreeClique)) {
                        junctionTreeClique = absorbingNode;
                    }

                    // Remove node from graph
                    removeNode(absorbedNode);

                }
                // There is not absortion, the separator must be checked
                else {
                    /*
                    System.out.println("Junction Tree clique: " + junctionTreeClique);
                    System.out.println("Junction Tree clique neighbour: " + junctionTreeCliqueNeighbor);
                    System.out.println("--");
                    */
                    neighbourChild = isChild(junctionTreeCliqueNeighbor, junctionTreeClique);
                    originalSeparatorVariables = neighbourChild ? junctionTreeCliqueNeighbor.getSeparatorVariables() : junctionTreeClique.getSeparatorVariables();
                    updatedSeparatorVariables = new ArrayList<>();
                    for (Variable originalSeparatorVariable : originalSeparatorVariables) {
                        if (junctionTreeCliqueNeighbor.getVariables().contains(originalSeparatorVariable) &&
                                junctionTreeClique.getVariables().contains(originalSeparatorVariable)) {
                            updatedSeparatorVariables.add(originalSeparatorVariable);
                        }
                    }
                    if (neighbourChild) {
                        junctionTreeCliqueNeighbor.separatorVariables = updatedSeparatorVariables;
                    }
                    else {
                        junctionTreeClique.separatorVariables = updatedSeparatorVariables;
                    }
                }
            }

        }

    }


    // Methods

    // Methods
    /**
     * @return The set of cliques = rootCliques + its children (recursively) +
     *         orphan cliques (<code>ArrayList</code> of <code>Node</code>s).
     */
    public List<ClusterOfVariables> getNodes ()
    {
        // rootCliques + its children (recursively)
        List<ClusterOfVariables> nodes = super.getNodes ();
        // orphan cliques. recovers them in a HashMap because there are stored
        // in orphanCliques: a HashMap<Variable, ArrayList<JunctionTreeClique>>
        Set<JunctionTreeClique> auxOrphanCliques = new HashSet<> ();
        for (List<JunctionTreeClique> array : orphanCliques.values ())
        {
            auxOrphanCliques.addAll(array);
        }
        nodes.addAll (auxOrphanCliques);
        return nodes;
    }

    /**
     * Change the <code>ClusterForest</code> structure to convert the given
     * <code>JunctionTreeClique</code> in rootCluster
     *
     * @param newRoot <code>JunctionTreeClique</code>.
     */
    public void convertToRoot(JunctionTreeClique newRoot) {
        Stack<ClusterOfVariables> cliquesStack = new Stack<> ();
        ClusterOfVariables actualClique = rootClusters.get (0);
        // Store cliques from newRoot to the actual root in a Stack
        List<ClusterOfVariables> parents = actualClique.getParents ();
        while (parents != null)
        {
            actualClique = parents.get (0);
            cliquesStack.add (actualClique);
            parents = actualClique.getParents ();
        }
        // Create the new cliques and redirect links
        ClusterOfVariables root = cliquesStack.pop ();
        ClusterOfVariables nextClique = cliquesStack.pop ();
        while (nextClique != null)
        {
            // removes old link
            removeLink (root, nextClique, true);
            // create new link
            addLink (nextClique, root, true);
            root.setSeparatorVariables (nextClique.getSeparatorVariables ());
            root = nextClique;
            nextClique = cliquesStack.pop ();
        }
        // The root has no separator
        newRoot.setSeparatorVariables (new ArrayList<Variable> ());
    }

    /**
     * @param junctionTreeClique <code>JunctionTreeClique</code>.
     */
    private void addOrphanClique (JunctionTreeClique junctionTreeClique)
    {
        // use the first separator variable as a key
        Variable key = junctionTreeClique.getSeparatorVariables ().get (0);
        List<JunctionTreeClique> cliqueList = orphanCliques.get (key);
        if (cliqueList == null)
        {
            cliqueList = new ArrayList<> ();
            orphanCliques.put (key, cliqueList);
        }
        cliqueList.add (junctionTreeClique);
    }

    /**
     * @param markovNet  This <code>markovNet</code> will be destroyed.
     * @param heuristic  <code>EliminationHeuristic</code>.
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>s.
     * @throws Exception
     */
    @SuppressWarnings("unused")
    private ClusterForest createForest(ProbNet markovNet,
                                       EliminationHeuristic heuristic,
                                       ArrayList<Node> queryNodes,
                                       ArrayList<Variable> decisionVariables)
            throws Exception {
        return new JunctionTreeForest(markovNet, heuristic, queryNodes, decisionVariables);
    }

    /**
     * When adding a clique to the <code>JunctionTreeForest</code> looks for the orphan
     * cliques than can be connected as children of that clique
     * @param clique A Junction Tree clique to be added to the <code>JunctionTreeForest</code>
     * @param cliqueVariables Clique variables
     */
    private void relocateOrphanCliques (JunctionTreeClique clique,
                                        List<Variable> cliqueVariables)
    {
        List<JunctionTreeClique> auxOrphanCliques;
        // Examines all the orphan cliques associated (in the hashMap)
        // with some of the variables in the clique
        for (Variable variable : cliqueVariables)
        {
            auxOrphanCliques = orphanCliques.get (variable);
            if (auxOrphanCliques != null)
            {
                for (JunctionTreeClique orphanClique : new ArrayList<>(auxOrphanCliques))
                {
                    // If all the separator variables in the orphan clique
                    // are contained in the (new) current clique,
                    // then the orphan clique turns into a
                    // child of the current clique
                    if (clique.containsAll (orphanClique.getSeparatorVariables ()))
                    {
                        addLink (clique, orphanClique, true);
                        auxOrphanCliques.remove (orphanClique);
                    }
                }
            }
        }
    }

    /**
     * <code>variables2Cluster</code> associates a variable with a clique that is
     * the root clique or that contains that variable in its separator.
     * @param clique
     */
    private void updateVariables2Clusters (JunctionTreeClique clique)
    {
        List<Variable> cliqueVariables = clique.getVariables ();
        for (Variable variable : cliqueVariables)
        {
            ClusterOfVariables cliqueVariable = variables2Clusters.get (variable);
            if (cliqueVariable == null)
            {
                variables2Clusters.put (variable, clique);
            }
            else
            {
                if ((cliqueVariable.separatorVariables != null)
                        && (!cliqueVariable.separatorVariables.contains (variable))
                        && ((clique.separatorVariables == null) || (clique.separatorVariables.contains (variable))))
                {
                    variables2Clusters.put (variable, clique);
                }
            }
        }
    }

    /**
     * @param variable <code>Variable</code>
     */
    void removeMarkovNetNode(Variable variable)
            throws DoEditException,
            NonProjectablePotentialException,
            WrongCriterionException {

        // The heuristic is not based in the structure as it is
        // is getting less variables, rather it takes the order from
        // the whole network.

        // The Node of the received variable is retrieved
        Node markovNetNode = markovNet.getNode(variable);

        // The neighbors of the received variables are retrieved
        List<Node> neighborNodes = markovNetNode.getNeighbors();

        // (cliqueNodes | cliqueVariables) are the (node | variable) of (neighborNodes | neighborVariables)
        List<Node> cliqueNodes = new ArrayList<>(neighborNodes);
        cliqueNodes.add(markovNetNode);
        List<Variable> cliqueVariables = new ArrayList<>();
        for (Node cliqueNode : cliqueNodes) {
            cliqueVariables.add(cliqueNode.getVariable());
        }


        // (separatorNodes | separatorVariables) are the (nodes | variables) having neighbors outside the clique
        List<Node> separatorNodes = new ArrayList<>();
        List<Variable> separatorVariables = new ArrayList<>();

        // (nodesToDelete | variablesToDelete) are the (cliqueNodes | cliqueVariables) that are not in the separator
        // In 2.4 algorithm, only the variable X is eliminated...
        List<Node> nodesToDelete = new ArrayList<>();
        List<Variable> variablesToDelete = new ArrayList<>();

        // Received variable is added to the list of elements to be deleted
        nodesToDelete.add(markovNetNode);
        variablesToDelete.add(variable);

        // The next piece of code is removed to implement the algorithm 2.4
            /*
			// classifies the nodes into separator nodes and nodes to be deleted
			for (Node neighbor : cliqueNodes) {
				Graph graph = markovNet.getGraph ();
				if (graph.hasNeighborsOutside (neighbor.getNode (),
						ProbNet.getNodesOfNodes (cliqueNodes))) {
					separatorNodes.add (neighbor);
					separatorNodes.add(neighbor.getNode());
					separatorVariables.add (neighbor.getVariable ());
				}
				else {
					//nodesToDelete.add (neighbor);
					//variablesToDelete.add (neighbor.getVariable ());
				}
			}
			*/

        // classifies the nodes into separator nodes and nodes to be deleted
        for (Node neighbor : neighborNodes) {
            separatorNodes.add(neighbor);
            separatorVariables.add(neighbor.getVariable());
        }

        // A clique is created with the cliqueVariables and the separatorVariables
        JunctionTreeClique clique = new JunctionTreeClique(this, cliqueVariables, separatorVariables);
        updateVariables2Clusters(clique);
        // extracts the potentials whose variables are all in the clique
        // (examines first the separator nodes) and assigns those potentials
        // to the clique
        ArrayList<Potential> potentialsToRemove;
        for (Node separatorNode : separatorNodes) {
            potentialsToRemove = new ArrayList<>();
            for (Potential auxPot : separatorNode.getPotentials()) {
                TablePotential potential = (TablePotential) auxPot;
                List<Variable> potentialVariables = potential.getVariables();
                if (clique.containsAll(potentialVariables)) {
                    potentialsToRemove.add(potential);
                    clique.addPriorPotential(potential);
                }
            }
            for (Potential potentialToRemove : potentialsToRemove) {
                separatorNode.removePotential(potentialToRemove);
            }
        }
        // extracts the potentials from the nodes to be deleted,
        // assigns those potentials to the clique and deletes those nodes
        for (Node nodeToDelete : nodesToDelete) {
            for (Potential auxPot : nodeToDelete.getPotentials()) {
                //for (Potential auxPot : nodeToDelete.getPotentials ()) {
                TablePotential potential;
                potential = (TablePotential) auxPot;
                clique.addPriorPotential(potential);
            }
            RemoveMarkovNetNodeEdit deleteMarkovNetNodeEdit;
            deleteMarkovNetNodeEdit = new RemoveMarkovNetNodeEdit(markovNet, nodeToDelete);
            try {
                markovNet.doEdit(deleteMarkovNetNodeEdit);
            } catch (ConstraintViolationException | CanNotDoEditException e) {
                throw new DoEditException(e);
            }
        }

        relocateOrphanCliques(clique, cliqueVariables);

        if (separatorVariables.isEmpty()) {
            setClusterAsRoot(clique);
        } else {
            // Algorithm 2.4
            // Marry those nodes in S(i) that where not already married
            markovNet.marry(separatorNodes);
            addOrphanClique(clique);
        }

    }

    /**
     * Returns the orphanCliques.
     * @return the orphanCliques.
     */
    public Map<Variable, List<JunctionTreeClique>> getOrphanCliques ()
    {
        return orphanCliques;
    }

}