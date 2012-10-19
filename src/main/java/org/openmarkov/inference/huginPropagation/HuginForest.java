/*
 * Copyright 2011 CISIAD, UNED, Spain Licensed under the European Union Public
 * Licence, version 1.1 (EUPL) Unless required by applicable law, this code is
 * distributed on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
 */

package org.openmarkov.inference.huginPropagation;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Stack;

import org.apache.log4j.Logger;
import org.openmarkov.core.action.CRemoveNodeEdit;
import org.openmarkov.core.action.PNESupport;
import org.openmarkov.core.exception.CanNotDoEditException;
import org.openmarkov.core.exception.ConstraintViolationException;
import org.openmarkov.core.exception.DoEditException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.inference.heuristic.EliminationHeuristic;
import org.openmarkov.core.model.graph.Graph;
import org.openmarkov.core.model.graph.Link;
import org.openmarkov.core.model.graph.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.ProbNode;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.Potential;

/**
 * This class implements an algorithm to create a Hugin tree from a Markov
 * network.
 * @author marias
 * @author fjdiez
 * @since OpenMarkov 1.0
 * @see ClusterForest
 * @see openmarkov.inference.hugin.HuginClique
 * @see openmarkov.inference.heuristics.EliminationHeuristic
 * @version 1.0
 */
public class HuginForest extends ClusterForest
{
    // Attributes
    /**
     * It is a variable that exists during the construction of the
     * <code>HuginForest</code>. It is the collection of the cliques waiting to
     * be assigned a parent in the <code>HuginForest</code>. Each clique comes
     * with its separator to the variables remaining in the MarkovNet. It is
     * implemented as a <code>HashMap</code> using the first separator variable
     * as a key.
     */
    protected HashMap<Variable, ArrayList<HuginClique>> orphanCliques;
    /** Used to build the <code>ClusterForest</code>. */
    protected ProbNet                                   markovNet;
    private Logger                                      logger;

    // Constructors
    /**
     * The <code>MarkovNet</code> received will be destroyed.
     * @param markovNet <code>MarkovNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @param logFile <code>LogFile</code>.
     * @param pNESupport <code>PNESupport</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws DoEditException
     * @throws NotEnoughMemoryException
     */
    public HuginForest (ProbNet markovNet, EliminationHeuristic heuristic, PNESupport pNESupport)
        throws NotEnoughMemoryException,
        DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        super ();
        this.markovNet = markovNet;
        this.pNESupport = pNESupport;
        this.logger = Logger.getLogger (HuginForest.class);
        orphanCliques = new HashMap<Variable, ArrayList<HuginClique>> ();
        // eliminate variables
        Variable variableToDelete = heuristic.getVariableToDelete ();
        // register the created heuristic as listener
        pNESupport.addUndoableEditListener (heuristic);
        while (variableToDelete != null)
        {
            deleteMarkovNetNode (variableToDelete, heuristic);
            variableToDelete = heuristic.getVariableToDelete ();
        }
        // removes the heuristic from pNESupport
        pNESupport.removeUndoableEditListener (heuristic);
    }

    /**
     * Create a <code>HuginForest</code> from a Markov network and an heuristic.
     * The Markov network received will be destroyed.
     * @argCondition <code>queryVariables</code> must have at least one
     *               variable.
     * @param markovNet <code>MarkovNet</code>.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>.
     * @param pNESupport <code>PNESupport</code>.
     * @throws WrongCriterionException
     * @throws NonProjectablePotentialException
     * @throws CanNotDoEditException
     * @throws ConstraintViolationException
     * @throws NotEnoughMemoryException
     * @throws DoEditException
     */
    public HuginForest (ProbNet markovNet,
                        EliminationHeuristic heuristic,
                        ArrayList<Node> queryNodes,
                        PNESupport pNESupport)
        throws NotEnoughMemoryException,
        ConstraintViolationException,
        CanNotDoEditException,
        NonProjectablePotentialException,
        WrongCriterionException,
        DoEditException
    {
        super ();
        this.markovNet = markovNet;
        this.pNESupport = pNESupport;
        markovNet.getGraph ().marry (queryNodes);
        ArrayList<ProbNode> probQueryNodes = ProbNet.getProbNodesOfNodes (queryNodes);
        orphanCliques = new HashMap<Variable, ArrayList<HuginClique>> ();
        // eliminate variables
        Variable variableToDelete = heuristic.getVariableToDelete ();
        while (variableToDelete != null)
        {
            CRemoveNodeEdit edit = new CRemoveNodeEdit (markovNet, variableToDelete);
            pNESupport.announceEdit (edit);
            deleteMarkovNetNode (variableToDelete, heuristic);
            try
            {
                pNESupport.doEdit (edit);
            }
            catch (Exception e)
            {
                logger.fatal (e);
            }
            variableToDelete = heuristic.getVariableToDelete ();
        }
        // If the query variables form a clique (containing no other variables)
        // they will remain in the graph when all the non-query variables
        // have been eliminated
        if (markovNet.getNumNodes () > 0)
        {
            deleteMarkovNetNode (probQueryNodes.get (0).getVariable (), heuristic);
        }
        else
        {
        }
    }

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
        // in orphanCliques: a HashMap<Variable, ArrayList<HuginClique>>
        HashMap<HuginClique, HuginClique> auxOrphanCliques = new HashMap<HuginClique, HuginClique> ();
        for (List<HuginClique> array : orphanCliques.values ())
        {
            for (HuginClique clique : array)
            {
                auxOrphanCliques.put (clique, clique);
            }
        }
        nodes.addAll (auxOrphanCliques.values ());
        return nodes;
    }

    /**
     * Change the <code>ClusterForest</code> structure to convert the given
     * <code>HuginClique</code> in rootCluster
     * @param newRoot <code>HuginClique</code>.
     */
    public void convertToRoot (HuginClique newRoot)
    {
        Stack<HuginClique> cliquesStack = new Stack<HuginClique> ();
        HuginClique actualClique = (HuginClique) rootClusters.get (0);
        // Store cliques from newRoot to the actual root in a Stack
        ArrayList<ClusterOfVariables> parents = actualClique.getParents ();
        while (parents != null)
        {
            actualClique = (HuginClique) parents.get (0);
            cliquesStack.add (actualClique);
            parents = actualClique.getParents ();
        }
        // Create the new cliques and redirect links
        HuginClique root = cliquesStack.pop ();
        HuginClique nextClique = cliquesStack.pop ();
        while (nextClique != null)
        {
            // removes old link
            graph.removeLink (root.getNode (), nextClique.getNode (), true);
            try
            { // create new link
                new Link (nextClique.getNode (), root.getNode (), true);
            }
            catch (Exception e)
            {
                logger.fatal (e);
            }
            root.setSeparatorVariables (nextClique.getSeparatorVariables ());
            root = nextClique;
            nextClique = cliquesStack.pop ();
        }
        // The root has no separator
        newRoot.setSeparatorVariables (new ArrayList<Variable> ());
    }

    /**
     * @param huginClique <code>HuginClique</code>.
     * @param orphanCliques <code>HashMap</code> with key =
     *            <code>Variable</code> and value = <code>ArrayList</code> of
     *            <code>HuginClique</code>.
     */
    private void addOrphanClique (HuginClique huginClique,
                                  HashMap<Variable, ArrayList<HuginClique>> orphanCliques)
    {
        // use the first separator variable as a key
        Variable key = huginClique.getSeparatorVariables ().get (0);
        ArrayList<HuginClique> cliqueList = orphanCliques.get (key);
        if (cliqueList == null)
        {
            cliqueList = new ArrayList<HuginClique> ();
            orphanCliques.put (key, cliqueList);
        }
        cliqueList.add (huginClique);
    }

    /**
     * @param markovNet This <code>markovNet</code> will be destroyed.
     * @param heuristic <code>EliminationHeuristic</code>.
     * @param queryNodes <code>ArrayList</code> of <code>Node</code>s.
     * @throws <code>Exception</code>
     */
    @SuppressWarnings("unused")
    private ClusterForest createForest (ProbNet markovNet,
                                        EliminationHeuristic heuristic,
                                        ArrayList<Node> queryNodes)
        throws Exception
    {
        return new HuginForest (markovNet, heuristic, queryNodes, pNESupport);
    }

    /**
     * When adding a clique to the <code>HuginForest</code> looks for the orphan
     * cliques than can be connected as children of that clique
     * @param clique A Hugin clique to be added to the <code>HuginForest</code>
     * @param cliqueVariables
     * @param variablesToDelete
     */
    @SuppressWarnings("unchecked")
    private void relocateOrphanCliques (HuginClique clique,
                                        ArrayList<Variable> cliqueVariables,
                                        ArrayList<Variable> variablesToDelete,
                                        HashMap<Variable, ArrayList<HuginClique>> orphanCliques)
    {
        ArrayList<HuginClique> auxOrphanCliques;
        // Examines all the orphan cliques associated (in the hashMap)
        // with some of the variables in the clique
        for (Variable variable : cliqueVariables)
        {
            auxOrphanCliques = orphanCliques.get (variable);
            if (auxOrphanCliques != null)
            {
                for (HuginClique orphanClique : (ArrayList<HuginClique>) auxOrphanCliques.clone ())
                {
                    // If all the separator variables in the orphan clique
                    // are contained in the (new) current clique,
                    // then the orphan clique turns into a
                    // child of the current clique
                    if (clique.containsAll (orphanClique.getSeparatorVariables ()))
                    {
                        try
                        {
                            graph.addLink (clique.getNode (), orphanClique.getNode (), true);
                        }
                        catch (Exception e)
                        {
                            logger.fatal (e);
                        }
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
    private void updateVariables2Clusters (HuginClique clique)
    {
        ArrayList<Variable> cliqueVariables = clique.getVariables ();
        for (Variable variable : cliqueVariables)
        {
            HuginClique cliqueVariable = (HuginClique) variables2Clusters.get (variable);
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

    @SuppressWarnings("unchecked")
    /** @param variable <code>Variable</code>
     * @param heuristic <code>EliminationHeuristic</code> */
    protected void deleteMarkovNetNode (Variable variable, EliminationHeuristic heuristic)
        throws NotEnoughMemoryException,
        DoEditException,
        NonProjectablePotentialException,
        WrongCriterionException
    {
        ProbNode markovNetNode = markovNet.getProbNode (variable);
        ArrayList<ProbNode> neighborNodes = ProbNet.getProbNodesOfNodes (markovNetNode.getNode ().getNeighbors ());
        // cliqueNodes = node + neighborNodes
        ArrayList<ProbNode> cliqueNodes = (ArrayList<ProbNode>) neighborNodes.clone ();
        cliqueNodes.add (markovNetNode);
        ArrayList<Variable> cliqueVariables = new ArrayList<Variable> ();
        for (ProbNode cliqueNode : cliqueNodes)
        {
            cliqueVariables.add (cliqueNode.getVariable ());
        }
        // separatorNodes = nodes having neighbors outside the clique
        ArrayList<ProbNode> separatorNodes = new ArrayList<ProbNode> ();
        ArrayList<Variable> separatorVariables = new ArrayList<Variable> ();
        // nodesToDelete = cliqueNodes that are not in the separator
        ArrayList<ProbNode> nodesToDelete = new ArrayList<ProbNode> ();
        ArrayList<Variable> variablesToDelete = new ArrayList<Variable> ();
        // classifies the nodes into separator nodes and nodes to be deleted
        for (ProbNode neighbor : cliqueNodes)
        {
            Graph graph = markovNet.getGraph ();
            if (graph.hasNeighborsOutside (neighbor.getNode (),
                                           ProbNet.getNodesOfProbNodes (cliqueNodes)))
            {
                separatorNodes.add (neighbor);
                separatorVariables.add (neighbor.getVariable ());
            }
            else
            {
                nodesToDelete.add (neighbor);
                variablesToDelete.add (neighbor.getVariable ());
            }
        }
        HuginClique clique = new HuginClique (this, cliqueVariables, separatorVariables);
        updateVariables2Clusters (clique);
        // extracts the potentials whose variables are all in the clique
        // (examines first the separator nodes) and assigns those potentials
        // to the clique
        ArrayList<Potential> potentialsToRemove;
        for (ProbNode separatorNode : separatorNodes)
        {
            potentialsToRemove = new ArrayList<Potential> ();
            for (Potential potential : separatorNode.getPotentials ())
            {
                ArrayList<Variable> potentialVariables = potential.getVariables ();
                if (clique.containsAll (potentialVariables))
                {
                    potentialsToRemove.add (potential);
                    clique.addPriorPotential (potential);
                }
            }
            for (Potential potentialToRemove : potentialsToRemove)
            {
                separatorNode.removePotential (potentialToRemove);
            }
        }
        // extracts the potentials from the nodes to be deleted,
        // assigns those potentials to the clique and deletes those nodes
        ArrayList<Node> siblings = null;
        for (ProbNode nodeToDelete : nodesToDelete)
        {
            for (Potential potential : ((ProbNode) nodeToDelete).getPotentials ())
            {
                clique.addPriorPotential (potential);
            }
            siblings = (ArrayList<Node>) nodeToDelete.getNode ().getSiblings ().clone ();
            Variable variableToDelete = nodeToDelete.getVariable ();
            for (Node sibling : siblings)
            {
                markovNet.removeLink (nodeToDelete, (ProbNode) sibling.getObject (), false);
            }
            markovNet.removeProbNode (markovNet.getProbNode (variableToDelete));
        }
        // marry siblings
        markovNet.getGraph ().marry (new ArrayList<Node> (siblings));
        relocateOrphanCliques (clique, cliqueVariables, variablesToDelete, orphanCliques);
        if (separatorVariables.isEmpty ())
        {
            setClusterAsRoot (clique);
        }
        else
        {
            addOrphanClique (clique, orphanCliques);
        }
    }
}
